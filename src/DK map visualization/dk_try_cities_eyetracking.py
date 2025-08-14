import time
import re
import threading
from typing import Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from shapely.geometry import Polygon, Point, LinearRing
from shapely.ops import unary_union
from shapely.validation import make_valid

#eyetracker connect
try:
    import tobii_research as tr
    _HAS_TOBII = True
except Exception:
    _HAS_TOBII = False

class TobiiGazeStream:

    def __init__(self, serial_number: Optional[str] = None, smoothing_alpha: float = 0.2):
        self.serial_number = serial_number
        self.alpha = float(np.clip(smoothing_alpha, 0.0, 1.0))
        self._et = None
        self._latest: Optional[Tuple[float, float, float]] = None
        self._lock = threading.Lock()

    def start(self):
        if not _HAS_TOBII:
            raise RuntimeError("tobii_research not available!")
        devices = tr.find_all_eyetrackers()
        if not devices:
            raise RuntimeError("There was no Tobii eyetrackers found!")
        if self.serial_number:
            for d in devices:
                if getattr(d, "serial_number", None) == self.serial_number:
                    self._et = d
                    break
            if self._et is None:
                raise RuntimeError(f"Tobii device with serial {self.serial_number} not found!")
        else:
            self._et = devices[0]
        self._et.subscribe_to(tr.EYETRACKER_GAZE_DATA, self._on_gaze, as_dictionary=True)
        return self

    def stop(self):
        if self._et is not None:
            try:
                self._et.unsubscribe_from(tr.EYETRACKER_GAZE_DATA, self._on_gaze)
            except Exception:
                pass
        self._et = None

    def __enter__(self): return self.start()
    def __exit__(self, *a): self.stop()

    def get_latest(self) -> Optional[Tuple[float, float, float]]:
        with self._lock:
            return None if self._latest is None else tuple(self._latest)

    def _on_gaze(self, gd: dict):
        def pick(side: str):
            pt = gd.get(f"{side}_gaze_point_on_display_area")
            ok = gd.get(f"{side}_gaze_point_validity", True)
            if not ok or not pt or pt[0] is None or pt[1] is None:
                return None
            return pt

        L, R = pick("left"), pick("right")
        if not L and not R:
            return
        if L and R:
            x, y = 0.5*(L[0]+R[0]), 0.5*(L[1]+R[1])
        else:
            x, y = (L or R)
        t = gd.get("system_time_stamp", time.time())
        if isinstance(t, (int, float)) and t > 1e6:  # µs → s
            t = t / 1e6

        with self._lock:
            if self._latest is None:
                self._latest = (x, y, float(t))
            else:
                px, py, _ = self._latest
                ax = self.alpha
                self._latest = (ax*x + (1-ax)*px, ax*y + (1-ax)*py, float(t))

def norm_to_axes(x_norm: float, y_norm: float, xlim, ylim):
    x = xlim[0] + x_norm * (xlim[1] - xlim[0])
    y = ylim[0] + (1.0 - y_norm) * (ylim[1] - ylim[0])
    return x, y

#map configuration (CRS = Coordinate Reference System)

METRIC_CRS = "EPSG:25832"  

REGION_IDLE_STRENGTH     = 0.15
REGION_GROWTH_STRENGTH   = 0.80
REGION_INFLUENCE_RADIUS  = 60_000.0

MUNI_GROWTH_STRENGTH     = 1.55
MUNI_INFLUENCE_RADIUS    = 28_000.0

MUNI_LABEL_MIN = 8
MUNI_LABEL_MAX = 8

COLOR_REGION_ACTIVE         = "#74ba78"   
COLOR_REGION_INACTIVE       = "#208346"  
COLOR_REGION_OUTLINE_ACTIVE = "#003a19"
COLOR_REGION_OUTLINE_INACT  = "#0F0F0F"

COLOR_MUNI_BOUNDARY         = "#208346"
COLOR_MUNI_ACTIVE_FILL      = "#208346"
COLOR_MUNI_LABEL            = "#003a19"
COLOR_REGION_LABEL          = "#0F0F0F"

#mechanism
class DenmarkFocusContextMap:

    def __init__(self,
                 activation_delay: float = 2.0,
                 region_ready_threshold: float = 0.98,
                 region_grow_tau: float = 2.0,
                 region_shrink_tau: float = 1.2,
                 muni_grow_tau: float = 2.0,
                 muni_shrink_tau: float = 1.0,
                 enable_gaze: bool = True,
                 gaze_serial_number: Optional[str] = None,
                 gaze_smoothing_alpha: float = 0.2,
                 show_gaze_dot: bool = True):

        self.activation_delay = float(activation_delay)
        self.region_ready_threshold = float(np.clip(region_ready_threshold, 0.85, 0.999999))
        self.region_grow_tau   = float(max(1e-6, region_grow_tau))
        self.region_shrink_tau = float(max(1e-6, region_shrink_tau))
        self.muni_grow_tau     = float(max(1e-6, muni_grow_tau))
        self.muni_shrink_tau   = float(max(1e-6, muni_shrink_tau))

        self.enable_gaze = bool(enable_gaze)
        self.show_gaze_dot = bool(show_gaze_dot)

        #load data
        gdf   = gpd.read_file("data/dk.json").explode(index_parts=True).reset_index(drop=True)
        munis = gpd.read_file("data/denmark-municipalities.geojson")
        if gdf.crs is None or munis.crs is None:
            raise ValueError("Error: Both input files must have a CRS!")
        self.gdf = gdf.to_crs(METRIC_CRS)
        self.municipality_gdf = munis.to_crs(METRIC_CRS)

        #original regions/municipaloties
        self.original_regions = self.gdf.copy()
        self.original_municipalities = self.municipality_gdf.copy()
        self._muni_sindex = self.original_municipalities.sindex

        #regions labels
        self.region_geoms, self.rings_by_region, self.region_labels = [], [], []

        def pick_label(r):
            for c in ["name","NAME","navn","REGION","Region","region","id","ID"]:
                if c in r and r[c] not in (None, ""):
                    t = str(r[c])
                    t = re.sub(r"\b(kommune|komunne)\b", "", t, flags=re.IGNORECASE)
                    t = " ".join(t.split())
                    return t.upper()
            return ""

        for _, row in self.original_regions.iterrows():
            geom = make_valid(row.geometry)
            self.region_geoms.append(geom)
            self.region_labels.append(pick_label(row))
            if geom.geom_type == "MultiPolygon":
                exteriors, holes = [], []
                for p in geom.geoms:
                    exteriors.append(list(p.exterior.coords))
                    holes.extend([list(r.coords) for r in p.interiors])
            else:
                exteriors = [list(geom.exterior.coords)]
                holes = [list(r.coords) for r in geom.interiors]
            self.rings_by_region.append((exteriors, holes))

        self._country_union = unary_union(self.region_geoms)

        #municipalities labels
        self.muni_geoms, self.rings_by_muni, self.muni_labels = [], [], []

        def pick_muni_label(r):
            for c in ["name","NAME","navn","kommune","KOMMUNE","label","LABEL","id","ID"]:
                if c in r and r[c] not in (None, ""):
                    t = str(r[c])
                    t = re.sub(r"\b(kommune|komunne)\b", "", t, flags=re.IGNORECASE)
                    t = re.sub(r"\s*[-–—/,]\s*$", "", t)
                    return " ".join(t.split())
            return ""

        for _, row in self.original_municipalities.iterrows():
            geom = make_valid(row.geometry)
            self.muni_geoms.append(geom)
            self.muni_labels.append(pick_muni_label(row))
            if geom.geom_type == "MultiPolygon":
                exteriors, holes = [], []
                for p in geom.geoms:
                    exteriors.append(list(p.exterior.coords))
                    holes.extend([list(r.coords) for r in p.interiors])
            else:
                exteriors = [list(geom.exterior.coords)]
                holes = [list(r.coords) for r in geom.interiors]
            self.rings_by_muni.append((exteriors, holes))

        #states
        n_regions = len(self.region_geoms)
        self.region_strengths = np.zeros(n_regions, dtype=float)
        self.active_region: int | None = None
        self.pending_region: int | None = None
        self.pending_region_start: float | None = None

        self.active_muni: int | None = None
        self.muni_strength: float = 0.0
        self.pending_muni: int | None = None
        self.pending_muni_start: float | None = None

        self.hover_region: int | None = None
        self.hover_muni: int | None = None

        self._last_update_time = time.time()

        #gaze state
        self.gaze_stream: Optional[TobiiGazeStream] = None
        self.gaze_xy_data: Optional[Tuple[float, float]] = None  

        #figure
        self.fig, self.ax = plt.subplots(figsize=(12, 12))
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_hover)
        self.fig.canvas.mpl_connect("close_event", self._on_close)

        #timer
        self.timer = self.fig.canvas.new_timer(interval=33)  
        self.timer.add_callback(self.update)
        self.timer.start()

        self.draw(force=True)
        plt.show()

    #cleaning on closing
    def _on_close(self, evt):
        try:
            self.timer.stop()
        except Exception:
            pass
        if self.gaze_stream is not None:
            try:
                self.gaze_stream.stop()
            except Exception:
                pass

    def safe_centroid(self, geometry):
        try:
            if geometry.is_empty:
                return None
            return geometry.centroid
        except Exception:
            return None

    def _densify_coords(self, coords, max_len):
        if len(coords) < 2:
            return coords
        out = []
        for (x1, y1), (x2, y2) in zip(coords[:-1], coords[1:]):
            out.append((x1, y1))
            dx, dy = x2 - x1, y2 - y1
            seg = float(np.hypot(dx, dy))
            if seg > max_len and seg > 0:
                n = int(np.ceil(seg / max_len)) - 1
                for k in range(1, n + 1):
                    t = k / (n + 1)
                    out.append((x1 + t * dx, y1 + t * dy))
        out.append(coords[-1])
        return out

    def get_transformation_params(self, focus_xy, level="region"):
        if level == "muni":
            return {
                "focus_center": np.asarray(focus_xy, dtype=float),
                "influence_radius": MUNI_INFLUENCE_RADIUS,
                "growth_strength":  MUNI_GROWTH_STRENGTH,
            }
        else:
            return {
                "focus_center": np.asarray(focus_xy, dtype=float),
                "influence_radius": REGION_INFLUENCE_RADIUS,
                "growth_strength":  REGION_GROWTH_STRENGTH,
            }

    def _transform_xy(self, xy, focus_center, strength, growth, radius):
        v = xy - focus_center
        d = np.hypot(v[:, 0], v[:, 1])
        s = growth * strength
        scale = 1.0 + np.where(d == 0.0, s, s * np.exp(-d / radius))
        return focus_center + v * scale[:, None]

    def _apply_transforms_chain(self, xy, chain):
        out = xy
        for (center, strength, growth, radius) in chain:
            if strength is None or strength <= 0.0:
                continue
            out = self._transform_xy(out, center, strength, growth, radius)
        return out

    def _handle_pointer_xy(self, x, y):
        morphed_geoms, chain = self.morph_geometry()
        p_disp = Point(x, y)

        hovered_region = None
        for idx, poly in enumerate(morphed_geoms):
            try:
                if not poly.is_empty and poly.contains(p_disp):
                    hovered_region = idx
                    break
            except Exception:
                continue
        self.hover_region = hovered_region

        #activation timer
        if hovered_region is not None:
            if self.pending_region != hovered_region:
                self.pending_region = hovered_region
                self.pending_region_start = time.time()
        else:
            self.hover_muni = None  

        self.hover_muni = None
        if self.active_region is not None and hovered_region == self.active_region and self._region_ready():
            reg_poly = morphed_geoms[self.active_region]
            polys, labels, idxs = self._transformed_municipal_polys_in_region(
                self.active_region, reg_poly, chain, return_indices=True
            )
            hit_muni = None
            for poly, i in zip(polys, idxs):
                try:
                    if not poly.is_empty and poly.contains(p_disp):
                        hit_muni = i
                        break
                except Exception:
                    continue
            if hit_muni is not None:
                self.hover_muni = hit_muni
                if self.pending_muni != hit_muni:
                    self.pending_muni = hit_muni
                    self.pending_muni_start = time.time()

    def on_hover(self, event):
        if not event.inaxes or event.xdata is None or event.ydata is None:
            self.hover_region = None
            self.hover_muni = None
            return
        self._handle_pointer_xy(event.xdata, event.ydata)

    def update(self):
        now = time.time()
        dt = max(0.0, now - self._last_update_time)
        self._last_update_time = now

        #using gaze instead of hovering 
        if self.gaze_stream is not None:
            sample = self.gaze_stream.get_latest()
            if sample is not None:
                x_norm, y_norm, _ = sample
                xlim, ylim = self.ax.get_xlim(), self.ax.get_ylim()
                gx, gy = norm_to_axes(x_norm, y_norm, xlim, ylim)
                self.gaze_xy_data = (gx, gy)
                self._handle_pointer_xy(gx, gy)

        if self.pending_region is not None and self.pending_region_start is not None:
            if (now - self.pending_region_start) >= self.activation_delay:
                if self.active_region != self.pending_region:
                    self.active_muni_reset()
                self.active_region = self.pending_region
                self.pending_region = None
                self.pending_region_start = None

        if self.active_region is not None:
            for i in range(len(self.region_strengths)):
                target = 1.0 if i == self.active_region else REGION_IDLE_STRENGTH
                cur = self.region_strengths[i]
                tau = self.region_grow_tau if target > cur else self.region_shrink_tau
                a = 1.0 - np.exp(-dt / tau)
                self.region_strengths[i] = float(np.clip(cur + (target - cur) * a, 0.0, 1.0))

        if (self.active_region is not None and
            self.pending_muni is not None and self.pending_muni_start is not None and
            self._region_ready()):
            if (now - self.pending_muni_start) >= self.activation_delay:
                self.active_muni = self.pending_muni
                self.pending_muni = None
                self.pending_muni_start = None

        if self.active_region is not None:
            target_m = 1.0 if self.active_muni is not None else 0.0
            cur_m = self.muni_strength
            tau_m = self.muni_grow_tau if target_m > cur_m else self.muni_shrink_tau
            a_m = 1.0 - np.exp(-dt / tau_m)
            self.muni_strength = float(np.clip(cur_m + (target_m - cur_m) * a_m, 0.0, 1.0))

        self.draw()

    def active_muni_reset(self):
        self.active_muni = None
        self.muni_strength = 0.0
        self.pending_muni = None
        self.pending_muni_start = None
        self.hover_muni = None

    def _build_chain(self):
        chain = []
        if self.active_region is not None:
            reg_geom = self.region_geoms[self.active_region]
            c = self.safe_centroid(reg_geom)
            if c is not None and self.region_strengths[self.active_region] > 1e-6:
                p = self.get_transformation_params(c.coords[0], level="region")
                chain.append((p["focus_center"], self.region_strengths[self.active_region],
                              p["growth_strength"], p["influence_radius"]))
        if self.active_region is not None and self.active_muni is not None and self.muni_strength > 1e-6:
            cm = self.safe_centroid(self.muni_geoms[self.active_muni])
            if cm is not None:
                pm = self.get_transformation_params(cm.coords[0], level="muni")
                chain.append((pm["focus_center"], self.muni_strength,
                              pm["growth_strength"], pm["influence_radius"]))
        return chain

    def _region_ready(self) -> bool:
        return (self.active_region is not None and
                self.region_strengths[self.active_region] >= self.region_ready_threshold)

    def _transformed_municipal_polys_in_region(self, reg_idx, morphed_region, chain, return_indices=False):
        infl = 100_000.0
        minx, miny, maxx, maxy = self.region_geoms[reg_idx].buffer(infl).bounds
        idxs = list(self._muni_sindex.intersection((minx, miny, maxx, maxy)))

        polys, labels, kept = [], [], []
        reg = self.region_geoms[reg_idx]
        for i in idxs:
            try:
                if not self.muni_geoms[i].intersects(reg):
                    continue
                exteriors, holes = self.rings_by_muni[i]
                all_ex_new = []
                for ex_coords in exteriors:
                    ex = np.asarray(ex_coords, dtype=float)
                    ex = self._apply_transforms_chain(ex, chain)
                    if (ex[0] != ex[-1]).any():
                        ex = np.vstack([ex, ex[0]])
                    all_ex_new.append(ex)
                holes_new = []
                for hole in holes:
                    h = np.asarray(hole, dtype=float)
                    hn = self._apply_transforms_chain(h, chain)
                    if (hn[0] != hn[-1]).any():
                        hn = np.vstack([hn, hn[0]])
                    if LinearRing(hn).is_ccw is False:
                        hn = hn[::-1]
                    holes_new.append(hn.tolist())
                poly = Polygon(all_ex_new[0].tolist(), holes_new) if len(all_ex_new) == 1 \
                       else unary_union([Polygon(ex.tolist(), holes_new) for ex in all_ex_new])
                poly = make_valid(poly)
                if not poly.is_empty:
                    poly = poly.intersection(morphed_region)
                if not poly.is_empty:
                    polys.append(poly)
                    labels.append(self.muni_labels[i])
                    kept.append(i)
            except Exception:
                continue
        if return_indices:
            return polys, labels, kept
        return polys, labels

    def morph_geometry(self):
        chain = self._build_chain()
        if not chain:
            return self.region_geoms, chain

        morphed = []
        for exteriors, hole_lists in self.rings_by_region:
            all_ex_new = []
            for ex_coords in exteriors:
                ex = np.asarray(ex_coords, dtype=float)
                ex_new = self._apply_transforms_chain(ex, chain)
                if (ex_new[0] != ex_new[-1]).any():
                    ex_new = np.vstack([ex_new, ex_new[0]])
                all_ex_new.append(ex_new)

            holes_new = []
            for hole in hole_lists:
                h = np.asarray(hole, dtype=float)
                hn = self._apply_transforms_chain(h, chain)
                if (hn[0] != hn[-1]).any():
                    hn = np.vstack([hn, hn[0]])
                if LinearRing(hn).is_ccw is False:
                    hn = hn[::-1]
                holes_new.append(hn.tolist())

            poly = Polygon(all_ex_new[0].tolist(), holes_new) if len(all_ex_new) == 1 \
                   else unary_union([Polygon(ex.tolist(), holes_new) for ex in all_ex_new])
            morphed.append(make_valid(poly))
        return morphed, chain

    def draw(self, force=False):
        self.ax.clear()
        morphed_geoms, chain = self.morph_geometry()

        #regions
        for i, poly in enumerate(morphed_geoms):
            if poly.is_empty:
                continue
            is_active = (i == self.active_region)
            try:
                gpd.GeoSeries([poly], crs=METRIC_CRS).plot(
                    ax=self.ax,
                    color=COLOR_REGION_ACTIVE if is_active else COLOR_REGION_INACTIVE,
                    edgecolor="none",
                    alpha=1.0 if is_active else 0.95,
                    zorder=1
                )
            except Exception:
                continue

            #municipalities in the active regions
            if is_active and self._region_ready() and chain:
                polys, labels = self._transformed_municipal_polys_in_region(i, poly, chain)
                if polys:
                    try:
                        gpd.GeoSeries(polys, crs=METRIC_CRS).plot(
                            ax=self.ax,
                            facecolor="none",
                            edgecolor=COLOR_MUNI_BOUNDARY,
                            linewidth=1.1,
                            alpha=0.95,
                            zorder=3
                        )
                    except Exception:
                        pass

                #active municipality
                if self.active_muni is not None and self.muni_strength > 0.02:
                    try:
                        exteriors, holes = self.rings_by_muni[self.active_muni]
                        all_ex_new = []
                        for ex_coords in exteriors:
                            ex = np.asarray(ex_coords, dtype=float)
                            exn = self._apply_transforms_chain(ex, chain)
                            if (exn[0] != exn[-1]).any():
                                exn = np.vstack([exn, exn[0]])
                            all_ex_new.append(exn)
                        holes_new = []
                        for hole in holes:
                            h = np.asarray(hole, dtype=float)
                            hn = self._apply_transforms_chain(h, chain)
                            if (hn[0] != hn[-1]).any():
                                hn = np.vstack([hn, hn[0]])
                            if LinearRing(hn).is_ccw is False:
                                hn = hn[::-1]
                            holes_new.append(hn.tolist())
                        hpoly = Polygon(all_ex_new[0].tolist(), holes_new) if len(all_ex_new) == 1 \
                                else unary_union([Polygon(ex.tolist(), holes_new) for ex in all_ex_new])
                        hpoly = make_valid(hpoly).intersection(poly)
                        if not hpoly.is_empty:
                            gpd.GeoSeries([hpoly], crs=METRIC_CRS).plot(
                                ax=self.ax, color=COLOR_MUNI_ACTIVE_FILL, edgecolor="none", alpha=0.6, zorder=2
                            )
                    except Exception:
                        pass

                #municipality label
                if (self.active_muni is not None and
                    self.hover_muni == self.active_muni and
                    self.muni_strength > 1e-6):
                    try:
                        cm = self.safe_centroid(self.muni_geoms[self.active_muni])
                        if cm is not None:
                            pt = np.array([[cm.x, cm.y]], dtype=float)
                            pt = self._apply_transforms_chain(pt, chain)[0]
                            label = self.muni_labels[self.active_muni]
                            if label:
                                fs = int(MUNI_LABEL_MIN + (MUNI_LABEL_MAX - MUNI_LABEL_MIN) *
                                         (float(self.muni_strength) ** 0.6))
                                self.ax.text(pt[0], pt[1], label, ha="center", va="center",
                                             fontsize=max(MUNI_LABEL_MIN, fs),
                                             color=COLOR_MUNI_LABEL, zorder=6)
                    except Exception:
                        pass

            #region
            try:
                gpd.GeoSeries([poly], crs=METRIC_CRS).plot(
                    ax=self.ax, facecolor="none",
                    edgecolor=COLOR_REGION_OUTLINE_ACTIVE if is_active else COLOR_REGION_OUTLINE_INACT,
                    linewidth=2.6 if is_active else 1.0, zorder=5
                )
            except Exception:
                pass

            #region label
            show_region_label = (self.hover_region == i) and not (is_active and self._region_ready())
            if show_region_label:
                c = self.safe_centroid(poly)
                label = self.region_labels[i]
                if c is not None and label:
                    self.ax.text(c.x, c.y, label, ha="center", va="center",
                                 fontsize=11, color=COLOR_REGION_LABEL, zorder=6)

        try:
            current_union = unary_union([g for g in morphed_geoms if not g.is_empty])
        except Exception:
            current_union = self._country_union
        minx, miny, maxx, maxy = current_union.bounds
        ominx, ominy, omaxx, omaxy = self._country_union.bounds
        minx, miny = min(minx, ominx), min(miny, ominy)
        maxx, maxy = max(maxx, omaxx), max(maxy, omaxy)
        w, h = max(1.0, maxx - minx), max(1.0, maxy - miny)
        pad = 0.08
        self.ax.set_xlim(minx - w * pad, maxx + w * pad)
        self.ax.set_ylim(miny - h * pad, maxy + h * pad)

        #gaze dot
        if self.show_gaze_dot and self.gaze_xy_data is not None:
            gx, gy = self.gaze_xy_data
            self.ax.scatter([gx], [gy], s=60, c='red', marker='o', zorder=10)

        self.ax.axis("off")
        self.fig.canvas.draw_idle()


if __name__ == "__main__":
    DenmarkFocusContextMap(
        activation_delay=2.0,
        region_ready_threshold=0.98,
        region_grow_tau=2.0,
        region_shrink_tau=1.2,
        muni_grow_tau=2.0,
        muni_shrink_tau=1.0,
        enable_gaze=True,           
        gaze_serial_number=None,   
        gaze_smoothing_alpha=0.2,
        show_gaze_dot=True
    )
