import time
import tobii_research as tr

ets = tr.find_all_eyetrackers()
et = ets[0]
print("Connected:", et.address, et.model, et.device_name, et.serial_number)

gx = gy = None
def on_gaze(data):
    global gx, gy
    L = data.get('left_gaze_point_on_display_area')
    R = data.get('right_gaze_point_on_display_area')
    if L and R and all(v is not None for v in (L[0],L[1],R[0],R[1])):
        gx = 0.5*(L[0]+R[0]); gy = 0.5*(L[1]+R[1])
    elif L and all(v is not None for v in (L[0],L[1])):
        gx, gy = L
    elif R and all(v is not None for v in (R[0],R[1])):
        gx, gy = R
    if gx is not None and gy is not None:
        print(f"gaze: {gx:.3f}, {gy:.3f}")

et.subscribe_to(tr.EYETRACKER_GAZE_DATA, on_gaze, as_dictionary=True)
time.sleep(10)  
et.unsubscribe_from(tr.EYETRACKER_GAZE_DATA, on_gaze)
print("done")
