class LineCrossingAnalytics:
    """
    Handles the geometric logic for line crossing detection.
    It tracks the temporal positions of object centroids and calculates intersections
    with a virtual boundary line defined by a linear equation.
    """
    def __init__(self, config):
        """
        Initializes the analytics engine with coordinates from the configuration.
        
        Args:
            config (dict): Configuration dictionary containing line coordinates.
        """
        line_cfg = config['analytics']['line_crossing']
        self.x1_line = line_cfg['x1']
        self.y1_line = line_cfg['y1']
        self.x2_line = line_cfg['x2']
        self.y2_line = line_cfg['y2']
        
        # Calculate the line equation parameters: A*x + B*y + C = 0
        # Derived from the two-point form of a line equation:
        # (y2 - y1)*x - (x2 - x1)*y + (x2*y1 - x1*y2) = 0
        self.A = self.y2_line - self.y1_line
        self.B = -(self.x2_line - self.x1_line)
        self.C = (self.x2_line * self.y1_line) - (self.x1_line * self.y2_line)
        
        # Dictionary to store the (x, y) centroid position of each object from the previous frame.
        # Key: object_id, Value: (x_center, y_bottom)
        self.previous_centroids = {}
        
        # Set to keep track of object IDs that have already crossed the line to avoid double counting.
        self.counted_ids = set()
        
        # A dictionary to maintain the count of valid line crossing events per class ID.
        # Key: class_id, Value: count
        self.class_counts = {}

    def evaluate_point(self, x, y):
        """
        Evaluates the position of a point (x, y) relative to the virtual line.
        
        Args:
            x (float): The x-coordinate of the point.
            y (float): The y-coordinate of the point.
            
        Returns:
            float: The scalar result of A*x + B*y + C. The sign of this result
                   indicates which side of the line the point lies on.
        """
        return (self.A * x) + (self.B * y) + self.C

    def process(self, tracks):
        """
        Processes the current frame's tracking data to detect line crossings.
        
        Args:
            tracks (list or numpy.ndarray): Array of active tracks. 
                Each track is expected to have at least [x1, y1, x2, y2, object_id, (optional) class_id].
                
        Returns:
            dict: The updated dictionary of crossing counts per class.
        """
        current_centroids = {}
        
        for trk in tracks:
            # Extract tracking data, accommodating optional class_id
            if len(trk) >= 5:
                x1, y1, x2, y2, obj_id = trk[:5]
                class_id = int(trk[5]) if len(trk) >= 6 else -1
            else:
                continue
            
            obj_id = int(obj_id)
            
            # Calculate the center-bottom coordinate of the bounding box.
            # This is typically the most stable and accurate point for representing
            # a person's feet or a vehicle's wheels making contact with the ground.
            x_center = (x1 + x2) / 2.0
            y_bottom = y2
            
            # Save the current centroid position for the next frame's comparison
            current_centroids[obj_id] = (x_center, y_bottom)
            
            # Skip objects that have already triggered a line-crossing event
            if obj_id in self.counted_ids:
                continue
                
            # Check if this object was present in the previous frame
            if obj_id in self.previous_centroids:
                prev_x, prev_y = self.previous_centroids[obj_id]
                
                # Evaluate the algebraic sign of the object's position in the previous and current frames
                val_prev = self.evaluate_point(prev_x, prev_y)
                val_curr = self.evaluate_point(x_center, y_bottom)
                
                # If the product of the two evaluations is negative, it means the signs are opposite.
                # Opposite signs geometrically imply that the line segment connecting the previous 
                # and current centroids intersects our virtual boundary line.
                if (val_prev * val_curr) < 0:
                    self.counted_ids.add(obj_id)
                    # Increment the counter for this specific class
                    self.class_counts[class_id] = self.class_counts.get(class_id, 0) + 1
                    
        # Update the temporal history. We discard objects that are no longer tracked
        # to prevent memory leaks over long video streams.
        self.previous_centroids = current_centroids
        
        return self.class_counts
