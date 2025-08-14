import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize, LinearSegmentedColormap
import tobii_research as tr

class TwoLevelHoverZoom:
    def __init__(self, rows=5, cols=7, sub_bins=(3,4),
                 hover_delay=2.0, fade_duration=1.0, point_delay=2.0,
                 demo_cell=None):
        
        #grid and timing parameters
        self.rows, self.cols = rows, cols
        self.bins1 = sub_bins[0]
        self.bins2 = self.bins1  
        self.hover_delay = hover_delay
        self.fade_duration = fade_duration
        self.point_delay = point_delay
        self.demo_cell = demo_cell

        #Tobii Pro connection
        found_eyetrackers = tr.find_all_eyetrackers()
        if not found_eyetrackers:
            raise RuntimeError("No eyetrackers found.")
        self.eyetracker = found_eyetrackers[0]
        print(f"Address: {self.eyetracker.address}")
        print(f"Model: {self.eyetracker.model}")
        print(f"Name: {self.eyetracker.device_name}")
        print(f"Serial number: {self.eyetracker.serial_number}")

        #gaze 
        self.gaze_x_norm = None
        self.gaze_y_norm = None
        self.eyetracker.subscribe_to(
            tr.EYETRACKER_GAZE_DATA, self._on_gaze, as_dictionary=True
        )

        #generate data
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

        #initialization
        self.wx0 = np.ones(cols)
        self.wy0 = np.ones(rows)
        self.tx0 = np.ones(cols)
        self.ty0 = np.ones(rows)
        self.wx1 = np.ones(self.bins1)
        self.wy1 = np.ones(self.bins1)
        self.tx1 = np.ones(self.bins1)
        self.ty1 = np.ones(self.bins1)
        self.hover0 = None
        self.start0 = None
        self.anim1 = None
        self.hover1 = None
        self.start1 = None
        self.anim2 = None
        self.pts0 = None
        self.c1 = None
        self.e1 = None
        self.pts2 = None
        self.c2 = None
        self.is_frozen = False
        self.frozen_wx0 = None
        self.frozen_wy0 = None
        self.frozen_tx0 = None
        self.frozen_ty0 = None
        self.frozen_wx1 = None
        self.frozen_wy1 = None
        self.show_level1 = False
        self.show_level2 = False
        self.sigma = 1.5
        self.minf = 0.1
        self.power = 7.0
        self.rate = 0.05

        #set up figure 
        self.fig, self.ax = plt.subplots(figsize=(12,8))
        self.fig.canvas.mpl_connect('axes_leave_event', lambda e: self._freeze_state())
        self.fig.canvas.mpl_connect('figure_leave_event', lambda e: self._freeze_state())
        self.fig.canvas.mpl_connect('close_event', self._on_close)

        #animation timer
        self.timer = self.fig.canvas.new_timer(interval=50)
        self.timer.add_callback(self.update)
        self.timer.start()

        #initial draw 
        self.draw()
        if self.demo_cell:
            i0, j0, i1, j1 = self.demo_cell
            now = time.time()
            self.hover0 = (i0, j0)
            self.start0 = now - self.hover_delay
            self.anim1 = now - self.fade_duration
            self.hover1 = (i1, j1)
            self.start1 = now - self.hover_delay
            self.anim2 = now - self.fade_duration
            self.draw()

        plt.show()
    
    def _on_close(self, event):

        try:
            self.eyetracker.unsubscribe_from(tr.EYETRACKER_GAZE_DATA, self._on_gaze)
        except Exception:
            pass
        self.timer.stop()

    def _on_gaze(self, gaze_data):
        left = gaze_data['left_gaze_point_on_display_area']
        right = gaze_data['right_gaze_point_on_display_area']
        print(f"Left eye: {left}\tRight eye: {right}")
        if left is not None and right is not None:
            self.gaze_x_norm = 0.5*(left[0]+right[0])
            self.gaze_y_norm = 0.5*(left[1]+right[1])
        else:
            eye = left or right
            self.gaze_x_norm, self.gaze_y_norm = eye

    def _freeze_state(self):
        if self.is_frozen:
            return
        self.is_frozen = True
        self.frozen_wx0 = self.wx0.copy()
        self.frozen_wy0 = self.wy0.copy()
        self.frozen_tx0 = self.tx0.copy()
        self.frozen_ty0 = self.ty0.copy()
        self.frozen_wx1 = self.wx1.copy()
        self.frozen_wy1 = self.wy1.copy()
        self.show_level1 = (self.anim1 is not None)
        self.show_level2 = (self.anim2 is not None)
        self.draw()

    def _process_hover(self, x, y):
        total_w, total_h = self.wx0.sum(), self.wy0.sum()
        if not (0 <= x <= total_w and 0 <= y <= total_h):
            self._freeze_state()
            return
        if self.is_frozen:
            self.is_frozen = False
            self.wx0, self.wy0 = self.frozen_wx0.copy(), self.frozen_wy0.copy()
            self.tx0, self.ty0 = self.frozen_tx0.copy(), self.frozen_ty0.copy()
            self.wx1, self.wy1 = self.frozen_wx1.copy(), self.frozen_wy1.copy()
            self.frozen_wx0 = self.frozen_wy0 = None
            self.frozen_tx0 = self.frozen_ty0 = None
            self.frozen_wx1 = self.frozen_wy1 = None
            self.show_level1 = self.show_level2 = False

        xe0 = np.concatenate([[0], np.cumsum(self.wx0)])
        ye0 = np.concatenate([[0], np.cumsum(self.wy0)])
        j0 = np.searchsorted(xe0, x, 'right') - 1
        i0 = np.searchsorted(ye0, y, 'right') - 1

        if self.hover0 != (i0, j0):
            self.hover0, self.start0, self.anim1, self.anim2, self.hover1 = ( (i0, j0), time.time(), None, None, None )
            x0a, x0b = self.xe0[j0], self.xe0[j0+1]
            y0a, y0b = self.ye0[i0], self.ye0[i0+1]
            mask0 = ((self.data[:,0] >= x0a)&(self.data[:,0] < x0b)&
                     (self.data[:,1] >= y0a)&(self.data[:,1] < y0b))
            self.pts0 = self.data[mask0]
            if self.pts0.size:
                c1, xe1, ye1 = np.histogram2d(
                    self.pts0[:,0], self.pts0[:,1],
                    bins=[self.bins1, self.bins1],
                    range=[[x0a, x0b], [y0a, y0b]]
                )
                self.c1, self.e1 = c1.T, (xe1, ye1)
            else:
                self.c1, self.e1 = np.zeros((self.bins1,self.bins1)), None
            self.wx1 = np.ones(self.bins1)
            self.wy1 = np.ones(self.bins1)
            self.tx1 = np.ones(self.bins1)
            self.ty1 = np.ones(self.bins1)
            self.start1 = None

        if self.anim1 and (time.time() - self.anim1 >= self.fade_duration) and self.c1 is not None:
            xr = (x - xe0[j0]) / (xe0[j0+1] - xe0[j0])
            yr = (y - ye0[i0]) / (ye0[i0+1] - ye0[i0])
            sj = min(int(xr * self.bins1), self.bins1 - 1)
            si = min(int(yr * self.bins1), self.bins1 - 1)
            if self.hover1 != (si, sj):
                self.hover1, self.start1, self.anim2 = ( (si, sj), time.time(), None )
                xe1, ye1 = self.e1
                self.x1a_data, self.x1b_data = xe1[sj], xe1[sj+1]
                self.y1a_data, self.y1b_data = ye1[si], ye1[si+1]
                mask1 = (
                    (self.pts0[:,0] >= self.x1a_data) & (self.pts0[:,0] < self.x1b_data) &
                    (self.pts0[:,1] >= self.y1a_data) & (self.pts0[:,1] < self.y1b_data)
                )
                self.pts2 = self.pts0[mask1]
                if self.pts2.size:
                    c2, _, _ = np.histogram2d(
                        self.pts2[:,0], self.pts2[:,1],
                        bins=[self.bins2, self.bins2],
                        range=[[self.x1a_data, self.x1b_data], [self.y1a_data, self.y1b_data]]
                    )
                    self.c2 = c2.T
                else:
                    self.c2 = np.zeros((self.bins2, self.bins2))


    def update(self):
        #map gaze to data coords and process
        if self.gaze_x_norm is not None:
            total_w, total_h = self.wx0.sum(), self.wy0.sum()
            gx = self.gaze_x_norm * total_w
            gy = (1.0 - self.gaze_y_norm) * total_h
            self._process_hover(gx, gy)

        if self.is_frozen:
            self.draw()
            return

        now = time.time()
               
        #trigger level-1
        if self.hover0 and not self.anim1 and now - self.start0 >= self.hover_delay:
            self.anim1 = now
            i0, j0 = self.hover0
            cx, cy = np.arange(self.cols)+0.5, np.arange(self.rows)+0.5
            wx = np.exp(-abs(cx-(j0+0.5))**2/(2*self.sigma**2))**self.power
            wy = np.exp(-abs(cy-(i0+0.5))**2/(2*self.sigma**2))**self.power
            rx = self.minf + (1-self.minf)*wx
            ry = self.minf + (1-self.minf)*wy
            bx = rx * (self.cols / rx.sum())
            by = ry * (self.rows / ry.sum())
            self.tx0 = np.maximum(self.tx0, bx) * (self.cols / np.maximum(self.tx0, bx).sum())
            self.ty0 = np.maximum(self.ty0, by) * (self.rows / np.maximum(self.ty0, by).sum())
        #ease level-0
        if self.anim1:
            self.wx0 += (self.tx0 - self.wx0) * self.rate
            self.wy0 += (self.ty0 - self.wy0) * self.rate
        #trigger level-2
        if (self.anim1 and now - self.anim1 >= self.fade_duration
            and self.hover1 and not self.anim2 and now - self.start1 >= self.hover_delay):
            self.anim2 = now
            i1, j1 = self.hover1
            pos = np.arange(self.bins1)+0.5
            w1x = np.exp(-abs(pos-(j1+0.5))**2/(2*self.sigma**2))**self.power
            w1y = np.exp(-abs(pos-(i1+0.5))**2/(2*self.sigma**2))**self.power
            r1x = self.minf + (1-self.minf)*w1x
            r1y = self.minf + (1-self.minf)*w1y
            b1x = r1x * (self.bins1 / r1x.sum())
            b1y = r1y * (self.bins1 / r1y.sum())
            self.tx1 = np.maximum(self.tx1, b1x) * (self.bins1 / np.maximum(self.tx1, b1x).sum())
            self.ty1 = np.maximum(self.ty1, b1y) * (self.bins1 / np.maximum(self.ty1, b1y).sum())
        #ease level-1
        if self.anim2:
            self.wx1 += (self.tx1 - self.wx1) * self.rate
            self.wy1 += (self.ty1 - self.wy1) * self.rate
        self.draw()


    def draw(self):
        self.ax.clear()
        now = time.time()

        if self.is_frozen:
            wx0, wy0 = self.frozen_wx0, self.frozen_wy0
            wx1, wy1 = self.frozen_wx1, self.frozen_wy1
        else:
            wx0, wy0 = self.wx0, self.wy0
            wx1, wy1 = self.wx1, self.wy1
        xe0 = np.concatenate([[0], np.cumsum(wx0)])
        ye0 = np.concatenate([[0], np.cumsum(wy0)])
        M0 = int(self.counts0.max())

        #draw level-0 grid
        for i in range(self.rows):
            for j in range(self.cols):
                x0a, x0b = xe0[j], xe0[j+1]
                y0a, y0b = ye0[i], ye0[i+1]
                cnt = int(self.counts0[j,i])
                if cnt > 0:
                    self.ax.add_patch(Rectangle(
                        (x0a, y0a), x0b-x0a, y0b-y0a,
                        facecolor=self.getc(cnt, M0, 'blue'), edgecolor='k', alpha=0.8
                    ))

        #draw subgrid level-1
        f1 = 1.0 if self.show_level1 else (
            min(1.0, (now - self.anim1)/self.fade_duration) if self.anim1 else 0.0
        )
        if self.c1 is not None and f1 > 0:
            i0, j0 = self.hover0
            x0a, x0b = xe0[j0], xe0[j0+1]
            y0a, y0b = ye0[i0], ye0[i0+1]
            ex = x0a + np.concatenate([[0], np.cumsum(wx1)/wx1.sum()*(x0b-x0a)])
            ey = y0a + np.concatenate([[0], np.cumsum(wy1)/wy1.sum()*(y0b-y0a)])
            M1 = int(self.c1.max() or 1)
            for si in range(self.bins1):
                for sj in range(self.bins1):
                    xa, xb = ex[sj], ex[sj+1]
                    ya, yb = ey[si], ey[si+1]
                    val = int(self.c1[si,sj])
                    alpha = (0.2 + 0.8*f1)*f1
                    col = self.getc(val, M1, 'green') if val else (0.9,0.9,0.9)
                    self.ax.add_patch(Rectangle((xa, ya), xb-xa, yb-ya, facecolor=col, edgecolor='k', alpha=alpha))
            self.ax.add_patch(Rectangle((x0a, y0a), x0b-x0a, y0b-y0a, fill=False, edgecolor='r', linewidth=2*f1))

        #draw subgrid level-2 + points
        f2 = 1.0 if self.show_level2 else (
            min(1.0, (now - self.anim2)/self.fade_duration) if self.anim2 else 0.0
        )
        if self.c2 is not None and f2 > 0:
            i0, j0 = self.hover0
            x0a, x0b = xe0[j0], xe0[j0+1]
            y0a, y0b = ye0[i0], ye0[i0+1]
            ex = x0a + np.concatenate([[0], np.cumsum(wx1)/wx1.sum()*(x0b-x0a)])
            ey = y0a + np.concatenate([[0], np.cumsum(wy1)/wy1.sum()*(y0b-y0a)])
            si, sj = self.hover1
            x1a, x1b = ex[sj], ex[sj+1]
            y1a, y1b = ey[si], ey[si+1]
            sw2 = (x1b - x1a)/self.bins2
            sh2 = (y1b - y1a)/self.bins2
            M2 = int(self.c2.max() or 1)
            for ii in range(self.bins2):
                for jj in range(self.bins2):
                    xa = x1a + jj*sw2
                    ya = y1a + ii*sh2
                    val = int(self.c2[ii,jj])
                    col = self.getc(val, M2, 'purple') if val else (0.9,0.9,0.9)
                    self.ax.add_patch(Rectangle((xa, ya), sw2, sh2, facecolor=col, edgecolor='k', alpha=f2))

            #show points after extra delay
            if self.pts2 is not None and self.pts2.size and now - self.anim2 >= self.fade_duration + self.point_delay:
                dx = (self.pts2[:,0] - self.x1a_data)/(self.x1b_data - self.x1a_data)
                dy = (self.pts2[:,1] - self.y1a_data)/(self.y1b_data - self.y1a_data)
                px = x1a + dx*(x1b - x1a)
                py = y1a + dy*(y1b - y1a)
                self.ax.scatter(px, py, s=10, c='black')
            self.ax.add_patch(Rectangle((x1a, y1a), x1b - x1a, y1b - y1a, fill=False, edgecolor='m', linewidth=2*f2))
        self.ax.set_xlim(0, xe0[-1])
        self.ax.set_ylim(0, ye0[-1])
        self.ax.set_aspect('equal')
        self.ax.axis('off')
        self.fig.canvas.draw_idle()
        
        #draw gaze point
        if self.gaze_x_norm is not None and self.gaze_y_norm is not None:
            total_w,total_h=self.wx0.sum(),self.wy0.sum()
            gx=self.gaze_x_norm*total_w; gy=(1.0-self.gaze_y_norm)*total_h
            self.ax.scatter([gx],[gy],s=60,c='red',marker='o',zorder=10)
        self.ax.set_xlim(0,xe0[-1]); self.ax.set_ylim(0,ye0[-1])
        self.ax.set_aspect('equal'); self.ax.axis('off')
        self.fig.canvas.draw_idle()

    def getc(self, count, max_count, ctype):
        if max_count == 0 or count == 0:
            return (0.9,0.9,0.9)
        cmap = plt.get_cmap({'blue':'Blues','green':'Greens','purple':'Purples'}[ctype])
        trunc = LinearSegmentedColormap.from_list(f"trunc_{ctype}", cmap(np.linspace(0.3,1.0,256)))
        norm = Normalize(vmin=0, vmax=max_count)
        return trunc(norm(count))

if __name__ == '__main__':
    TwoLevelHoverZoom(rows=5, cols=7, sub_bins=(3,4),
                      hover_delay=2.0, fade_duration=1.0,
                      point_delay=2.0, demo_cell=(2,3,1,1))
