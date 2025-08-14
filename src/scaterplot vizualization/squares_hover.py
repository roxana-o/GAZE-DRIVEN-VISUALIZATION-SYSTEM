import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize, LinearSegmentedColormap

class TwoLevelHoverZoom:
    def __init__(self, rows=5, cols=7, sub_bins=(3,4),
                 hover_delay=2.0, fade_duration=1.0, point_delay=2.0,
                 demo_cell=None):  
        self.rows, self.cols = rows, cols
        self.bins1, self.bins2 = sub_bins
        self.bins2 = self.bins1

        self.hover_delay = hover_delay
        self.fade_duration = fade_duration
        self.point_delay = point_delay  
        self.demo_cell = demo_cell      

        # generate data
        np.random.seed(42)
        pts = np.vstack([
            np.random.normal([2,3],0.3,(300,2)),
            np.random.normal([5,1],0.5,(400,2)),
            np.random.uniform([0,0],[cols,rows],(300,2))
        ])
        pts[:,0] = np.clip(pts[:,0], 0, cols-1e-3)
        pts[:,1] = np.clip(pts[:,1], 0, rows-1e-3)
        self.data = pts
        self.counts0, self.xe0, self.ye0 = np.histogram2d(
            pts[:,0], pts[:,1], bins=[cols, rows]
        )

        self.wx0 = np.ones(cols); self.wy0 = np.ones(rows)
        self.tx0 = np.ones(cols); self.ty0 = np.ones(rows)

        self.wx1 = np.ones(self.bins1)
        self.wy1 = np.ones(self.bins1)
        self.tx1 = np.ones(self.bins1)
        self.ty1 = np.ones(self.bins1)

        self.hover0 = None; self.start0 = None; self.anim1 = None
        self.hover1 = None; self.start1 = None; self.anim2 = None
        self.pts0 = None; self.c1 = None; self.e1 = None
        self.c2 = None; self.pts2 = None
        self.x1a_data = self.x1b_data = None
        self.y1a_data = self.y1b_data = None

        self.sigma, self.minf = 1.5, 0.1
        self.power, self.rate = 7.0, 0.05

        self.fig, self.ax = plt.subplots(figsize=(12,8))
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_hover)
        self.timer = self.fig.canvas.new_timer(interval=50)
        self.timer.add_callback(self.update)
        self.timer.start()

        self.fig.canvas.mpl_connect('close_event', lambda event: self.timer.stop())

        # initial draw 
        self.draw()
        if self.demo_cell:
            i0,j0,i1,j1 = self.demo_cell
            now = time.time()

            self.hover0 = (i0,j0)
            self.start0 = now - self.hover_delay
            self.anim1  = now - self.fade_duration
            self.hover1 = (i1,j1)
            self.start1 = now - self.hover_delay
            self.anim2  = now - self.fade_duration
            self.draw()

        plt.show()

    def on_hover(self, event):
        if not event.inaxes:
            return
        x, y = event.xdata, event.ydata
        W, H = self.wx0.sum(), self.wy0.sum()
        if not (0 <= x <= W and 0 <= y <= H):
            return

        xe0 = np.concatenate([[0], np.cumsum(self.wx0)])
        ye0 = np.concatenate([[0], np.cumsum(self.wy0)])
        j0 = np.searchsorted(xe0, x, 'right') - 1
        i0 = np.searchsorted(ye0, y, 'right') - 1

        if self.hover0 != (i0, j0):
            self.hover0 = (i0, j0)
            self.start0 = time.time()
            self.anim1 = self.anim2 = None
            self.hover1 = None

            x0a, x0b = self.xe0[j0], self.xe0[j0+1]
            y0a, y0b = self.ye0[i0], self.ye0[i0+1]
            mask0 = (
                (self.data[:,0] >= x0a) & (self.data[:,0] < x0b) &
                (self.data[:,1] >= y0a) & (self.data[:,1] < y0b)
            )
            self.pts0 = self.data[mask0]
            if self.pts0.size:
                c1, xe1, ye1 = np.histogram2d(
                    self.pts0[:,0], self.pts0[:,1],
                    bins=[self.bins1, self.bins1],
                    range=[[x0a, x0b], [y0a, y0b]]
                )
                self.c1 = c1.T; self.e1 = (xe1, ye1)
            else:
                self.c1 = np.zeros((self.bins1, self.bins1)); self.e1 = None

            self.wx1 = np.ones(self.bins1)
            self.wy1 = np.ones(self.bins1)
            self.tx1 = np.ones(self.bins1)
            self.ty1 = np.ones(self.bins1)
            self.start1 = None

        # level-1, level-2 hover logic
        if (self.anim1 and time.time() - self.anim1 >= self.fade_duration
            and self.c1 is not None):
            xe0 = np.concatenate([[0], np.cumsum(self.wx0)])
            ye0 = np.concatenate([[0], np.cumsum(self.wy0)])
            x0a, x0b = xe0[self.hover0[1]], xe0[self.hover0[1]+1]
            y0a, y0b = ye0[self.hover0[0]], ye0[self.hover0[0]+1]
            xr = (event.xdata - x0a) / (x0b - x0a)
            yr = (event.ydata - y0a) / (y0b - y0a)
            sj = min(int(xr * self.bins1), self.bins1 - 1)
            si = min(int(yr * self.bins1), self.bins1 - 1)
            if self.hover1 != (si, sj):
                self.hover1 = (si, sj)
                self.start1 = time.time()
                self.anim2 = None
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
                        range=[[self.x1a_data, self.x1b_data],
                               [self.y1a_data, self.y1b_data]]
                    )
                    self.c2 = c2.T
                else:
                    self.c2 = np.zeros((self.bins2, self.bins2))

    def update(self):
        now = time.time()
        # level-1 trigger
        if (self.hover0 and not self.anim1
            and now - self.start0 >= self.hover_delay):
            self.anim1 = now
            i0, j0 = self.hover0
            cx = np.arange(self.cols) + .5
            cy = np.arange(self.rows) + .5
            wx = np.exp(-abs(cx - (j0+.5))**2/(2*self.sigma**2))**self.power
            wy = np.exp(-abs(cy - (i0+.5))**2/(2*self.sigma**2))**self.power
            rx = self.minf + (1-self.minf)*wx
            ry = self.minf + (1-self.minf)*wy
            bx = rx*(self.cols/rx.sum()); by = ry*(self.rows/ry.sum())
            nx = np.maximum(self.tx0, bx); ny = np.maximum(self.ty0, by)
            self.tx0 = nx*(self.cols/nx.sum()); self.ty0 = ny*(self.rows/ny.sum())

        if self.anim1:
            self.wx0 += (self.tx0 - self.wx0)*self.rate
            self.wy0 += (self.ty0 - self.wy0)*self.rate

        # level-2 trigger
        if (self.anim1 and now - self.anim1 >= self.fade_duration
            and self.hover1 and not self.anim2
            and now - self.start1 >= self.hover_delay):
            self.anim2 = now
            i1, j1 = self.hover1
            c1 = np.arange(self.bins1) + .5
            w1x = np.exp(-abs(c1 - (j1+.5))**2/(2*self.sigma**2))**self.power
            w1y = np.exp(-abs(c1 - (i1+.5))**2/(2*self.sigma**2))**self.power
            r1x = self.minf + (1-self.minf)*w1x
            r1y = self.minf + (1-self.minf)*w1y
            b1x = r1x*(self.bins1/r1x.sum()); b1y = r1y*(self.bins1/r1y.sum())
            n1x = np.maximum(self.tx1, b1x); n1y = np.maximum(self.ty1, b1y)
            self.tx1 = n1x*(self.bins1/n1x.sum()); self.ty1 = n1y*(self.bins1/n1y.sum())

        if self.anim2 and self.wx1 is not None:
            self.wx1 += (self.tx1 - self.wx1)*self.rate
            self.wy1 += (self.ty1 - self.wy1)*self.rate

        self.draw()

    def draw(self):
        now = time.time()
        self.ax.clear()
        xe0 = np.concatenate([[0], np.cumsum(self.wx0)])
        ye0 = np.concatenate([[0], np.cumsum(self.wy0)])
        M0 = int(self.counts0.max())

        # draw main grid
        for i in range(self.rows):
            for j in range(self.cols):
                x0a, x0b = xe0[j], xe0[j+1]
                y0a, y0b = ye0[i], ye0[i+1]
                c = int(self.counts0[j,i])
                if c > 0:
                    self.ax.add_patch(Rectangle(
                        (x0a,y0a), x0b-x0a, y0b-y0a,
                        facecolor=self.getc(c,M0,'blue'),
                        edgecolor='k', alpha=0.8))

        # draw level-1
        f1 = 1 if (self.anim1 and now - self.anim1 >= self.fade_duration) else \
             min(1, ((now - self.anim1)/self.fade_duration if self.anim1 else 0))
        if self.c1 is not None and f1>0:
            i0,j0 = self.hover0
            x0a,x0b = xe0[j0], xe0[j0+1]
            y0a,y0b = ye0[i0], ye0[i0+1]
            ex = x0a + np.concatenate([[0], np.cumsum(self.wx1)/self.wx1.sum()*(x0b-x0a)])
            ey = y0a + np.concatenate([[0], np.cumsum(self.wy1)/self.wy1.sum()*(y0b-y0a)])
            M1 = int(self.c1.max() or 1)
            for si in range(self.bins1):
                for sj in range(self.bins1):
                    xa,xb = ex[sj], ex[sj+1]; ya,yb = ey[si], ey[si+1]
                    cc = int(self.c1[si,sj]); alpha = (0.2+0.8*f1)*f1
                    col = self.getc(cc,M1,'green') if cc else (0.9,0.9,0.9)
                    self.ax.add_patch(Rectangle((xa,ya),xb-xa,yb-ya,facecolor=col,
                                                edgecolor='k',alpha=alpha))
            self.ax.add_patch(Rectangle((x0a,y0a),x0b-x0a,y0b-y0a,
                                        fill=False,edgecolor='r',
                                        linewidth=2*f1))

        # draw level-2 + points
        f2 = 1 if (self.anim2 and now - self.anim2 >= self.fade_duration) else \
             min(1, ((now - self.anim2)/self.fade_duration if self.anim2 else 0))
        if self.c2 is not None and f2>0:
            i0,j0 = self.hover0
            x0a,x0b = xe0[j0], xe0[j0+1]
            y0a,y0b = ye0[i0], ye0[i0+1]
            ex = x0a + np.concatenate([[0], np.cumsum(self.wx1)/self.wx1.sum()*(x0b-x0a)])
            ey = y0a + np.concatenate([[0], np.cumsum(self.wy1)/self.wy1.sum()*(y0b-y0a)])
            si,sj = self.hover1
            x1a_disp, x1b_disp = ex[sj], ex[sj+1]
            y1a_disp, y1b_disp = ey[si], ey[si+1]
            sw2 = (x1b_disp-x1a_disp)/self.bins2
            sh2 = (y1b_disp-y1a_disp)/self.bins2
            M2 = int(self.c2.max() or 1)
            for ii in range(self.bins2):
                for jj in range(self.bins2):
                    xa = x1a_disp+jj*sw2; ya = y1a_disp+ii*sh2
                    cc = int(self.c2[ii,jj]); alpha = f2
                    col = self.getc(cc,M2,'purple') if cc else (0.9,0.9,0.9)
                    self.ax.add_patch(Rectangle((xa,ya),sw2,sh2,
                                                facecolor=col,edgecolor='k',alpha=alpha))
                    
            # show points after fade + extra delay
            if (self.pts2 is not None and self.pts2.size and
                    now - self.anim2 >= self.fade_duration + self.point_delay):
                dx = (self.pts2[:,0] - self.x1a_data)/(self.x1b_data - self.x1a_data)
                dy = (self.pts2[:,1] - self.y1a_data)/(self.y1b_data - self.y1a_data)
                px = x1a_disp + dx*(x1b_disp - x1a_disp)
                py = y1a_disp + dy*(y1b_disp - y1a_disp)
                self.ax.scatter(px, py, s=10, c='black')
            self.ax.add_patch(Rectangle((x1a_disp,y1a_disp),
                                        x1b_disp-x1a_disp,
                                        y1b_disp-y1a_disp,
                                        fill=False,edgecolor='m',
                                        linewidth=2*f2))

        self.ax.set_xlim(0, xe0[-1])
        self.ax.set_ylim(0, ye0[-1])
        self.ax.set_aspect('equal')
        self.ax.axis('off')
        self.fig.canvas.draw_idle()

    def getc(self, c, m, name):
        if m == 0 or c == 0:
            return (0.9,0.9,0.9)
        cmap = plt.get_cmap({'blue':'Blues','green':'Greens','purple':'Purples'}[name])
        trunc = LinearSegmentedColormap.from_list(f"t_{name}",
                    cmap(np.linspace(0.3,1,256)))
        return trunc(Normalize(vmin=0, vmax=m)(c))

if __name__ == '__main__':
    TwoLevelHoverZoom(
        rows=5, cols=7,
        sub_bins=(3,4),     
        hover_delay=2.0,
        fade_duration=1.0,
        point_delay=2.0,
        demo_cell=(2,3,1,1)  
    )
