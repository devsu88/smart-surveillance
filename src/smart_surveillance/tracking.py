import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


def iou_batch(bb_test, bb_gt):
    """
    Computes the Intersection over Union (IoU) between two sets of bounding boxes.
    This is used to measure how much the predicted tracking boxes overlap with 
    the newly detected bounding boxes.
    
    Args:
        bb_test (numpy.ndarray): Array of bounding boxes from detections.
        bb_gt (numpy.ndarray): Array of bounding boxes from active trackers.
        
    Returns:
        numpy.ndarray: An IoU matrix of shape (len(bb_test), len(bb_gt)).
    """
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    # Calculate coordinates for the intersection rectangles
    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    
    # Calculate width and height of the intersection rectangles
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h
    
    # Compute the IoU (Intersection area / Union area)
    o = wh / ((bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
              + (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1]) - wh)
    return o

def convert_bbox_to_z(bbox):
    """
    Takes a bounding box in the form [x1, y1, x2, y2] and returns it in the 
    Kalman Filter observation format [x, y, s, r] where:
      x, y: center coordinates of the box.
      s: scale (area) of the box.
      r: aspect ratio (width / height).
    """
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w / 2.
    y = bbox[1] + h / 2.
    s = w * h
    r = w / float(h)
    return np.array([x, y, s, r]).reshape((4, 1))

def convert_x_to_bbox(x, score=None):
    """
    Converts a bounding box from the Kalman Filter internal state [x, y, s, r] 
    back to the standard coordinate format [x1, y1, x2, y2].
    """
    w = np.sqrt(x[2] * x[3])
    h = x[2] / w
    if score is None:
        return np.array([x[0] - w / 2., x[1] - h / 2., x[0] + w / 2., x[1] + h / 2.]).reshape((1, 4))
    else:
        return np.array([x[0] - w / 2., x[1] - h / 2., x[0] + w / 2., x[1] + h / 2., score]).reshape((1, 5))

class KalmanBoxTracker:
    """
    This class represents the internal state of individual tracked objects.
    It encapsulates a Kalman Filter to predict the object's position in the next frame.
    """
    def __init__(self, bbox, track_id):
        """
        Initializes a tracker using the initial bounding box detection.
        The id is assigned by the owning SortTracker, so ids restart for every tracker instance.
        """
        # Define a constant velocity model (7 state variables, 4 observed variables)
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        
        # State transition matrix
        self.kf.F = np.array([[1,0,0,0,1,0,0],
                              [0,1,0,0,0,1,0],
                              [0,0,1,0,0,0,1],
                              [0,0,0,1,0,0,0],
                              [0,0,0,0,1,0,0],
                              [0,0,0,0,0,1,0],
                              [0,0,0,0,0,0,1]])
                              
        # Measurement function matrix
        self.kf.H = np.array([[1,0,0,0,0,0,0],
                              [0,1,0,0,0,0,0],
                              [0,0,1,0,0,0,0],
                              [0,0,0,1,0,0,0]])
                              
        # Covariance matrices tuned for bounding box tracking
        self.kf.R[2:, 2:] *= 10.
        self.kf.P[4:, 4:] *= 1000.
        self.kf.P *= 10.
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        
        self.kf.x[:4] = convert_bbox_to_z(bbox)
        
        # Tracking metadata
        self.time_since_update = 0
        self.id = track_id
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        
        # Store the class category (e.g. Person, Car) to carry it over across frames
        self.class_id = -1

    def update(self, bbox):
        """
        Updates the Kalman filter state vector with a newly observed bounding box.
        """
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(convert_bbox_to_z(bbox))

    def predict(self):
        """
        Advances the state vector and returns the predicted bounding box estimate 
        for the current frame based on the object's velocity.
        """
        # Prevent the bounding box scale from going negative
        if ((self.kf.x[6] + self.kf.x[2]) <= 0):
            self.kf.x[6] *= 0.0
            
        self.kf.predict()
        self.age += 1
        
        if (self.time_since_update > 0):
            self.hit_streak = 0
            
        self.time_since_update += 1
        self.history.append(convert_x_to_bbox(self.kf.x))
        
        return self.history[-1]

    def get_state(self):
        """
        Returns the current bounding box estimate.
        """
        return convert_x_to_bbox(self.kf.x)

def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):
    """
    Assigns incoming detections to existing tracked objects using the Hungarian Algorithm
    over the Intersection-over-Union (IoU) distance matrix.
    
    Args:
        detections (numpy.ndarray): N detections in the current frame.
        trackers (numpy.ndarray): M predicted positions of active trackers.
        iou_threshold (float): Minimum IoU required to consider a match valid.
        
    Returns:
        tuple: (matched_indices, unmatched_detections, unmatched_trackers)
    """
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)
        
    if len(detections) == 0:
        return np.empty((0, 2), dtype=int), np.empty((0,), dtype=int), np.arange(len(trackers))

    # Compute the IoU cost matrix between all detections and trackers
    iou_matrix = iou_batch(detections, trackers)
    
    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_threshold).astype(np.int32)
        # Fast path: if there are no ambiguities, assign directly
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_indices = np.stack(np.where(a), axis=1)
        else:
            # Slow path: use the Hungarian algorithm (linear_sum_assignment)
            # We negate the IoU matrix because the algorithm minimizes cost (we want to maximize IoU)
            matched_indices = linear_sum_assignment(-iou_matrix)
            matched_indices = np.asarray(matched_indices).T
    else:
        matched_indices = np.empty((0, 2))

    # Identify detections that weren't assigned to any tracker
    unmatched_detections = []
    for d, det in enumerate(detections):
        if d not in matched_indices[:, 0]:
            unmatched_detections.append(d)
            
    # Identify trackers that didn't receive any detection
    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if t not in matched_indices[:, 1]:
            unmatched_trackers.append(t)

    # Filter out matches where the IoU is below our confidence threshold
    matches = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))
            
    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)

    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)

class SortTracker:
    """
    Simple Online and Realtime Tracking (SORT).
    Orchestrates the creation, updating, and deletion of KalmanBoxTrackers.
    """
    def __init__(self, max_age=1, min_hits=3, iou_threshold=0.3):
        """
        Args:
            max_age (int): Maximum number of frames to keep a tracker alive without a detection.
            min_hits (int): Minimum number of consecutive detections before a tracker is considered valid.
            iou_threshold (float): Minimum IoU score for matching detections to trackers.
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        self._next_id = 0

    def update(self, dets=None):
        """
        Updates the tracker with the detections from the current frame.
        
        Args:
            dets: numpy array of detections in format [[x1, y1, x2, y2, score, (optional) class_id], ...]
            
        Returns:
            numpy.ndarray: Array of valid tracking results in format [[x1, y1, x2, y2, id, class_id], ...]
        """
        if dets is None:
            dets = np.empty((0, 5))
        self.frame_count += 1
        
        # 1. Predict the new locations of all existing trackers
        trks = np.zeros((len(self.trackers), 5))
        to_del = []
        ret = []
        
        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()[0]
            trk[:] = [pos[0], pos[1], pos[2], pos[3], 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
                
        # Remove invalid predicted trackers (NaNs)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)
            
        # 2. Associate new detections to the predicted tracker locations
        matched, unmatched_dets, _ = associate_detections_to_trackers(dets, trks, self.iou_threshold)

        # 3. Update matched trackers with the actual assigned detections
        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :4])
            # If the detection contains a class_id, persist it in the tracker
            if dets.shape[1] >= 6:
                self.trackers[m[1]].class_id = dets[m[0], 5]

        # 4. Create and initialize new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i, :4], self._next_id)
            self._next_id += 1
            if dets.shape[1] >= 6:
                trk.class_id = dets[i, 5]
            self.trackers.append(trk)
            
        # 5. Format the return payload and prune dead trackers
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()[0]
            
            # Ensure the tracker has lived long enough to be considered valid
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                # We return the object's ID (+1 to keep it 1-indexed) and its persisted class category
                ret.append(np.concatenate((d, [trk.id + 1, trk.class_id])).reshape(1, -1))
                
            i -= 1
            
            # Remove tracklets that have not been seen for 'max_age' frames
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)
                
        if len(ret) > 0:
            return np.concatenate(ret)
            
        # Return an empty array of shape (0, 6) if no active tracks exist
        return np.empty((0, 6))
