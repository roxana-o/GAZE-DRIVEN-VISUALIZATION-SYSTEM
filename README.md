# GAZE-DRIVEN INTERACTIVE VISUALIZATION SYSTEM

This project presents an interactive visualization system that combines eye-tracking with focus+context
techniques to enable dynamic zooming in scatterplots and geospatial maps. The system automatically
detects the user’s gaze position and intelligently adjusts the view, magnifying areas of interest while
preserving an overview of the entire dataset.

## Getting Started

### Technical Requirements
Hardware: Tobii Pro Nano  
Software: PYTHON 3.8.10, TOBII RESEARCH SDK, TOBII PRO EYE TRACKER MANAGER.  
<img width="1500" height="616" alt="image" src="https://github.com/user-attachments/assets/f1dcd81d-7211-452a-a03d-942c8d672d4b" />


### Eyetracker Setup
1. Create an account and register the device.
2. Install Tobii Pro Eye Tracker Manager.
3. Install the Eye Tracker Driver.
4. Mounting: Center the provided plate on your monitor’s lower bezel, then attach the Tobii tracker. Use only the
supplied USB extension to ensure it receives enough power.
5. Configuration: Launch Tobii Pro Eye Tracker Manager, install the driver via the “+” button and create a
Display Setup profile.
6. Calibration: Complete the calibration routine and verify that gaze points fall on the targets.
7. Search and download the required version of Python (Python 3.8.10).
8. Participant Setup: When using the device, position participants so their head remains within the track box and
seat them in a stable chair to minimize movement.

For additional details regarding device setup instructions, please check Tobii Connect Documentation.

### Use Case Demonstration  

I) SCATTERPLOTS  
1. GLOBAL OVERVIEW  
Launch the app. You will immediately see a 7×5 density heatmap of the entire dataset.

2. FIRST-LEVEL ZOOM  
You direct your gaze to one of the grid cells and hold it there for about 2 seconds. That cell then “pops” open into a 3×3
subgrid, while the rest of the heatmap remains visible in the background (focus+context).
If your gaze moves outside the grid area, the zoom holds its current state (visualization "freezes)". In other words,
animations pause, keeping the last focused view on screen until you look back. Alternative behaviors (such as zooming
out to the full overview or panning to recenter when gaze returns) where explored, but they caused confusing jumps or
lost context. The freeze-in-place strategy proved superior: it preserves continuity around your point of interest and lets
you glance away to consult other data, take notes or reset your gaze, without losing your state in the visualization.

3. SECOND-LEVEL ZOOM  
Continued gaze on a particular subcell triggers a second zoom, revealing also the data points from the dataset. Even at
the deepest zoom level, the full heatmap is subtly visible in the background, so you never lose sight of the overall data
distribution. Throughout this process, you see a bright red dot that tracks exactly where you are looking, confirming that your gaze is
being captured and mapped correctly.

![project1](https://github.com/user-attachments/assets/75f3596e-47d8-48b2-bde2-7ee1bd618b8a)


II) GEOSPATIAL MAPS  
1. GLOBAL OVERVIEW  
Launch the app to see a clean Denmark base map with its 5 regions. Municipalities are hidden at first. If eye-tracking is
enabled, a red dot shows your current gaze.

2. FIRST-LEVEL ZOOM  
You direct your gaze to one of the regions and hold it there for about 2 seconds. That region expands smoothly while
the others gently shrink to keep the whole map in view (focus+context). As the region reaches its target size, its municipality borders fade in and the region label hides to reduce clutter.

3. SECOND-LEVEL ZOOM  
Hold your gaze on a municipality to trigger the second-level zoom. It enlarges smoothly and a label with its name appears. The surrounding region stays visible throughout.

![project2](https://github.com/user-attachments/assets/4a5742e5-2d21-48ce-9f37-f588d4accc06)
