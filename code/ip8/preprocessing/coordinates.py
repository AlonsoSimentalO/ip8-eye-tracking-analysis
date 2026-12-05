import math
import struct


def f32(value): return struct.unpack('<f',struct.pack('<f',value))[0]


def project_pixels(row, geometry):
    """Frozen Ismini projection convention, including known export residuals."""
    result=dict(row); width=geometry['display_width_px']; height=geometry['display_height_px']
    sx=f32(width/geometry['tracking_width_mm']); sy=f32(height/geometry['tracking_height_mm'])
    for eye in ['left','right']:
        invalid=row['validity_'+eye]==4; x=row['gaze_'+eye+'_x_mm']; y=row['gaze_'+eye+'_y_mm']
        result['gaze_'+eye+'_x_px']=None if invalid else round(f32(x*sx))
        result['gaze_'+eye+'_y_px']=None if invalid else round(f32(height-f32(y*sy)))
    for axis in ['x','y']:
        left=result['gaze_left_'+axis+'_px']; right=result['gaze_right_'+axis+'_px']
        result['gaze_average_'+axis+'_px']=right if left is None else left if right is None else math.trunc((left+right)/2)
    return result
