"""Unfiltered numerical diagnostics, explicitly distinct from valid gaze metrics."""
import numpy as np


def raw_projection(data,geometry):
    """Use every finite native channel, irrespective of validity or screen bounds.

    No code-4-to-NaN conversion, validity-dependent eye selection, clipping,
    depth bounds or eye-switch segmentation. Nonfinite inputs are retained in
    the source and explicitly recorded as mathematically uncomputable.
    """
    gaze=np.stack([np.column_stack([data['gaze_left_x_mm'],data['gaze_left_y_mm']]),
                   np.column_stack([data['gaze_right_x_mm'],data['gaze_right_y_mm']])],axis=1).astype(float)
    eyes=np.asarray(data['candidate_eye_positions'],float).reshape(-1,2,3)
    channels=np.concatenate([gaze,eyes],axis=2)
    finite=np.isfinite(channels).all(axis=2);n=finite.sum(axis=1)
    average=np.where(finite[:,:,None],channels,0).sum(axis=1)/np.maximum(n,1)[:,None]
    good=n>0;average[~good]=np.nan
    mm=np.column_stack([average[:,:2],np.zeros(len(n))]);eye=average[:,2:]
    normalized=np.column_stack([average[:,0]/geometry['tracking_width_mm'],1-average[:,1]/geometry['tracking_height_mm']])
    # Constant state prevents segmentation at changes in available eye channels.
    state=np.ones(len(n),np.uint8)
    return mm,eye,good,state,normalized,n


def raw_rms(xy,weights):
    """Unbounded RMS for raw finite coordinates, including invalid/off-display values."""
    usable=np.isfinite(xy).all(axis=1)&np.isfinite(weights)&(weights>0)
    if not usable.any():return None
    x=xy[usable];w=weights[usable];center=np.average(x,axis=0,weights=w)
    value=float(np.sqrt(np.average(np.sum((x-center)**2,axis=1),weights=w)))
    return value if np.isfinite(value) else None
