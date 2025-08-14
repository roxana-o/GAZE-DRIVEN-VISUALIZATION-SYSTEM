from .zoom import TwoLevelHoverZoom
from .renderer import ZoomRenderer
import matplotlib.pyplot as plt

if __name__ == '__main__':
    zoom = TwoLevelHoverZoom(rows=5, cols=7, bins1=3,
                             hover_delay=2.0, fade_duration=1.0,
                             point_delay=2.0, demo_cell=(2,3,1,1))
    renderer = ZoomRenderer(zoom)
    plt.show()
