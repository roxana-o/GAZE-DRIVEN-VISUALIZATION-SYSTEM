import matplotlib.pyplot as plt
from .zoom import TwoLevelHoverZoom

class ZoomRenderer:
    def __init__(self, zoom: 'TwoLevelHoverZoom'):
        self.zoom = zoom
        self.fig, self.ax = plt.subplots(figsize=(12,8))
        self._connect_events()
        self.timer = self.fig.canvas.new_timer(interval=50)
        self.timer.add_callback(self.zoom.update)
        self.timer.start()
        self.draw()

    def _connect_events(self):
        self.fig.canvas.mpl_connect('motion_notify_event', self.zoom.on_hover)
        self.fig.canvas.mpl_connect('axes_leave_event',   lambda e: self.zoom._freeze_state())
        self.fig.canvas.mpl_connect('figure_leave_event', lambda e: self.zoom._freeze_state())
        self.fig.canvas.mpl_connect('close_event',        lambda e: self.timer.stop())

    def draw(self):
        self.zoom.draw(self.ax)
        self.fig.canvas.draw_idle()
