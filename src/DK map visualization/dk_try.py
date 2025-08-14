import time
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from collections import defaultdict


class DenmarkFocusContextMap:
    def __init__(self, hover_delay=0.5):
        self.hover_delay = hover_delay
        self.gdf = gpd.read_file('data/dk.json')
        self.gdf = self.gdf.explode(index_parts=True).reset_index(drop=True)

        self.original_geometries = [
            geom for g in self.gdf.geometry
            for geom in (g.geoms if g.geom_type == 'MultiPolygon' else [g])
        ]

        self.vertices_by_region = [list(poly.exterior.coords) for poly in self.original_geometries]
        self.all_points = list(set(pt for region in self.vertices_by_region for pt in region))

        self.hover_region = None
        self.hover_point = None
        self.hover_start_time = None
        self.current_strength = 0.0

        self.fig, self.ax = plt.subplots(figsize=(12, 12))
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_hover)
        self.timer = self.fig.canvas.new_timer(interval=50)
        self.timer.add_callback(self.update)
        self.timer.start()

        self.draw()
        plt.show()

    def on_hover(self, event):
        if not event.inaxes:
            self.hover_region = None
            return

        pt = Point(event.xdata, event.ydata)
        for idx, geom in enumerate(self.original_geometries):
            if geom.contains(pt):
                if self.hover_region != idx:
                    self.hover_region = idx
                    self.hover_start_time = time.time()
                    self.hover_point = pt
                return

        self.hover_region = None
        self.hover_point = None
        self.hover_start_time = None

    def update(self):
        now = time.time()
        if self.hover_region is not None and self.hover_start_time is not None:
            elapsed = now - self.hover_start_time
            self.current_strength = min(1.0, (elapsed - self.hover_delay) / 1.0) if elapsed > self.hover_delay else 0.0
        else:
            self.current_strength = max(0.0, self.current_strength * 0.9)

        self.draw()

    def morph_geometry(self):
        if self.hover_region is None or self.current_strength <= 0.01:
            return self.original_geometries

        focus_center = np.array(self.original_geometries[self.hover_region].centroid.coords[0])

        influence_radius = 0.6  # higher = smoother
        growth_strength = 1.8  

        point_map = {}
        for pt in self.all_points:
            pt_array = np.array(pt)
            distance = np.linalg.norm(pt_array - focus_center)
            if distance == 0:
                scale = 1 + growth_strength * self.current_strength
            else:
                distortion = 1 + growth_strength * self.current_strength * np.exp(-distance / influence_radius)
                scale = distortion

            direction = pt_array - focus_center
            new_pt = focus_center + scale * direction
            point_map[pt] = tuple(new_pt)

        morphed = []
        for region in self.vertices_by_region:
            new_coords = [point_map[pt] for pt in region]
            if new_coords[0] != new_coords[-1]:
                new_coords.append(new_coords[0])
            morphed.append(Polygon(new_coords))

        return morphed

    def draw(self):
        self.ax.clear()
        morphed_geoms = self.morph_geometry()

        for i, poly in enumerate(morphed_geoms):
            if i == self.hover_region:
                color = '#dd8452'; alpha = 1.0; linewidth = 2.0
            else:
                color = '#4c72b0'; alpha = 0.7; linewidth = 0.8

            gpd.GeoSeries([poly]).plot(
                ax=self.ax,
                color=color,
                edgecolor='black',
                linewidth=linewidth,
                alpha=alpha
            )

            if i == self.hover_region:
                centroid = poly.centroid
                self.ax.text(
                    centroid.x, centroid.y,
                    f"Region {i}",
                    ha='center', va='center',
                    fontsize=12,
                    bbox=dict(facecolor='white', alpha=0.8, edgecolor='none')
                )

        bounds = unary_union(self.original_geometries).bounds
        width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
        self.ax.set_xlim(bounds[0] - width*0.1, bounds[2] + width*0.1)
        self.ax.set_ylim(bounds[1] - height*0.1, bounds[3] + height*0.1)

        self.ax.set_title("Denmark: Focus + Context Map", fontsize=14)
        self.ax.axis("off")
        self.fig.canvas.draw_idle()


if __name__ == '__main__':
    DenmarkFocusContextMap(hover_delay=0.3)
