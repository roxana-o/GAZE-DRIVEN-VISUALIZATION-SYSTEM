import time
import numpy as np
import tobii_research as tr

class TwoLevelHoverZoom:
    def __init__(self, rows, cols, bins1,
                 hover_delay=2.0, fade_duration=1.0, point_delay=2.0,
                 demo_cell=None):
        self.rows, self.cols = rows, cols
        self.bins1 = bins1
        self.bins2 = bins1  
        self.hover_delay = hover_delay
        self.fade_duration = fade_duration
        self.point_delay = point_delay
        self.demo_cell = demo_cell

        # setup
        found = tr.find_all_eyetrackers()
        if not found:
            raise RuntimeError("No eyetrackers found.")
        self.eyetracker = found[0]
        print(f"Connected to Tobii device: {self.eyetracker.device_name}")
        
        self.gaze_x_norm = None
        self.gaze_y_norm = None
        self.eyetracker.subscribe_to(
            tr.EYETRACKER_GAZE_DATA,
            self._on_gaze,
            as_dictionary=True
        )

        # generate data
        np.random.seed(42)
        pts = np.vstack([
            np.random.normal([2,3], 0.3, (300,2)),
            np.random.normal([5,1], 0.5, (400,2)),
            np.random.uniform([0,0], [cols,rows], (300,2))
        ])
        pts[:,0] = np.clip(pts[:,0], 0, cols - 1e-3)
        pts[:,1] = np.clip(pts[:,1], 0, rows - 1e-3)
        self.data = pts
        self.counts0, self.xe0, self.ye0 = np.histogram2d(
            pts[:,0], pts[:,1], bins=[cols, rows]
        )

        # initialization
        self._init_weights()
        self._init_state()

    def _init_weights(self):
        # level-0 
        self.wx0 = np.ones(self.cols)
        self.wy0 = np.ones(self.rows)
        self.tx0 = np.ones(self.cols)
        self.ty0 = np.ones(self.rows)
        # level-1 
        self.wx1 = np.ones(self.bins1)
        self.wy1 = np.ones(self.bins1)
        self.tx1 = np.ones(self.bins1)
        self.ty1 = np.ones(self.bins1)

        # smoothing params
        self.sigma, self.minf, self.power, self.rate = 1.5, 0.1, 7.0, 0.05

    def _init_state(self):
        # hover state
        self.hover0 = self.start0 = self.anim1 = None
        self.hover1 = self.start1 = self.anim2 = None
        self.pts0 = self.c1 = self.e1 = None
        self.pts2 = self.c2 = None
        # frozen state
        self.is_frozen = False
        self.freeze_ts = None
        for name in ('wx0','wy0','tx0','ty0','wx1','wy1','tx1','ty1'):
            setattr(self, 'frozen_'+name, None)
        self.show_level1 = False
        self.show_level2 = False

    def _on_gaze(self, gaze_data):
        left  = gaze_data['left_gaze_point_on_display_area']
        right = gaze_data['right_gaze_point_on_display_area']
        if left and right:
            self.gaze_x_norm = 0.5*(left[0]+right[0])
            self.gaze_y_norm = 0.5*(left[1]+right[1])
        else:
            eye = left or right
            self.gaze_x_norm, self.gaze_y_norm = eye

    def _freeze_state(self):
        if self.is_frozen:
            return
        self.is_frozen = True
        self.freeze_ts = time.time()

        for name in ('wx0','wy0','tx0','ty0','wx1','wy1','tx1','ty1'):
            setattr(self, 'frozen_'+name, getattr(self, name).copy())
        self.show_level1 = (self.anim1 is not None)
        self.show_level2 = (self.anim2 is not None)

    def on_hover(self, event):

        if not event.inaxes or event.xdata is None:
            return self._freeze_state()
        x, y = event.xdata, event.ydata

        # bounds check
        W = self.frozen_wx0.sum() if self.is_frozen else self.wx0.sum()
        H = self.frozen_wy0.sum() if self.is_frozen else self.wy0.sum()
        if x<0 or x>W or y<0 or y>H:
            return self._freeze_state()
        
        # unfreeze
        if self.is_frozen:
            dt = time.time() - self.freeze_ts
            for t in ('start0','anim1','start1','anim2'):
                val = getattr(self, t)
                setattr(self, t, val+dt if val else None)
            for name in ('wx0','wy0','tx0','ty0','wx1','wy1','tx1','ty1'):
                setattr(self, name, getattr(self, 'frozen_'+name).copy())
            self.is_frozen = False
            for name in ('frozen_wx0','frozen_wy0','frozen_tx0','frozen_ty0',
                         'frozen_wx1','frozen_wy1','frozen_tx1','frozen_ty1'):
                setattr(self, name, None)
            self.show_level1 = self.show_level2 = False

        # hover update
        self._process_hover(x, y)

    def _process_hover(self, x, y):
        xe0 = np.concatenate([[0], np.cumsum(self.wx0)])
        ye0 = np.concatenate([[0], np.cumsum(self.wy0)])
        j0 = np.searchsorted(xe0, x, 'right') - 1
        i0 = np.searchsorted(ye0, y, 'right') - 1

        # new level 0 hover
        if (i0,j0) != self.hover0:
            self.hover0, self.start0 = (i0,j0), time.time()
            self.anim1 = self.hover1 = self.start1 = self.anim2 = None
            self.show_level1 = self.show_level2 = False
            # level 1
            x0a,x0b = self.xe0[j0], self.xe0[j0+1]
            y0a,y0b = self.ye0[i0], self.ye0[i0+1]
            mask = (
                (self.data[:,0]>=x0a)&(self.data[:,0]<x0b)&
                (self.data[:,1]>=y0a)&(self.data[:,1]<y0b)
            )
            self.pts0 = self.data[mask]
            if self.pts0.size:
                c1,xe1,ye1 = np.histogram2d(
                    self.pts0[:,0], self.pts0[:,1],
                    bins=[self.bins1]*2,
                    range=[[x0a,x0b],[y0a,y0b]]
                )
                self.c1, self.e1 = c1.T, (xe1,ye1)
            else:
                self.c1, self.e1 = np.zeros((self.bins1,self.bins1)), None

            # reset level 1 weights
            self.wx1.fill(1); self.wy1.fill(1)
            self.tx1.fill(1); self.ty1.fill(1)

        # level 2 logic once level 1 finished
        if self.anim1 and (time.time()-self.anim1>=self.fade_duration) and self.c1 is not None:
            xr = (x - xe0[j0])/(xe0[j0+1]-xe0[j0])
            yr = (y - ye0[i0])/(ye0[i0+1]-ye0[i0])
            sj = min(int(xr*self.bins1), self.bins1-1)
            si = min(int(yr*self.bins1), self.bins1-1)
            if (si,sj) != self.hover1:
                self.hover1, self.start1 = (si,sj), time.time()
                self.anim2 = None
                xe1,ye1 = self.e1
                self.x1a_data, self.x1b_data = xe1[sj], xe1[sj+1]
                self.y1a_data, self.y1b_data = ye1[si], ye1[si+1]
                mask2 = (
                    (self.pts0[:,0]>=self.x1a_data)&(self.pts0[:,0]<self.x1b_data)&
                    (self.pts0[:,1]>=self.y1a_data)&(self.pts0[:,1]<self.y1b_data)
                )
                self.pts2 = self.pts0[mask2]
                if self.pts2.size:
                    c2,_,_ = np.histogram2d(
                        self.pts2[:,0], self.pts2[:,1],
                        bins=[self.bins2]*2,
                        range=[[self.x1a_data,self.x1b_data],[self.y1a_data,self.y1b_data]]
                    )
                    self.c2 = c2.T
                else:
                    self.c2 = np.zeros((self.bins2,self.bins2))

    def update(self):
        if self.is_frozen:
            return
        now = time.time()
        # level 1 bump trigger
        if self.hover0 and not self.anim1 and now-self.start0>=self.hover_delay:
            self.anim1 = now
            i0,j0 = self.hover0
            cx = np.arange(self.cols)+0.5
            cy = np.arange(self.rows)+0.5
            wx = np.exp(-((cx-(j0+0.5))**2)/(2*self.sigma**2))**self.power
            wy = np.exp(-((cy-(i0+0.5))**2)/(2*self.sigma**2))**self.power
            rx = self.minf + (1-self.minf)*wx
            ry = self.minf + (1-self.minf)*wy
            bx = rx*(self.cols/rx.sum())
            by = ry*(self.rows/ry.sum())
            self.tx0 = np.maximum(self.tx0,bx)*(self.cols/self.tx0.sum())
            self.ty0 = np.maximum(self.ty0,by)*(self.rows/self.ty0.sum())
        # ease level-0
        if self.anim1:
            self.wx0 += (self.tx0-self.wx0)*self.rate
            self.wy0 += (self.ty0-self.wy0)*self.rate
        # level-2 bump trigger
        if (self.anim1 and now-self.anim1>=self.fade_duration and
            self.hover1 and not self.anim2 and now-self.start1>=self.hover_delay):
            self.anim2 = now
            i1,j1 = self.hover1
            pos = np.arange(self.bins1)+0.5
            w1x = np.exp(-((pos-(j1+0.5))**2)/(2*self.sigma**2))**self.power
            w1y = np.exp(-((pos-(i1+0.5))**2)/(2*self.sigma**2))**self.power
            r1x = self.minf + (1-self.minf)*w1x
            r1y = self.minf + (1-self.minf)*w1y
            b1x = r1x*(self.bins1/r1x.sum())
            b1y = r1y*(self.bins1/r1y.sum())
            self.tx1 = np.maximum(self.tx1,b1x)*(self.bins1/self.tx1.sum())
            self.ty1 = np.maximum(self.ty1,b1y)*(self.bins1/self.ty1.sum())
        # ease level-1
        if self.anim2:
            self.wx1 += (self.tx1-self.wx1)*self.rate
            self.wy1 += (self.ty1-self.wy1)*self.rate

    def getc(self, count, max_count, ctype):
        # color mapping helper
        from matplotlib.colors import Normalize, LinearSegmentedColormap
        import matplotlib.pyplot as plt
        if max_count==0 or count==0:
            return (0.9,0.9,0.9)
        cmap = plt.get_cmap({'blue':'Blues','green':'Greens','purple':'Purples'}[ctype])
        trunc = LinearSegmentedColormap.from_list(
            f"trunc_{ctype}", cmap(np.linspace(0.3,1.0,256))
        )
        norm = Normalize(vmin=0, vmax=max_count)
        return trunc(norm(count))

    def cleanup(self):
        # unsubscribe and cleanup
        try:
            self.eyetracker.unsubscribe_from(
                tr.EYETRACKER_GAZE_DATA, self._on_gaze
            )
        except Exception:
            pass
    def draw(self, *args, **kwargs):
        pass
