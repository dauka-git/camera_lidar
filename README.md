# LiDAR-Camera Fusion

## Launch

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the fusion script:
   ```bash
   python perception_fusion.py --rgb data/rgb_frames --lidar data/lidar_frames --fps 5
   ```

3. Default outputs:
   - `output.mp4`
   - `validation_overlay.png`

4. Optional arguments:
   - `--calib calib.txt` : path to the KITTI calibration file
   - `--output output.mp4` : output video file name
   - `--validation validation_overlay.png` : validation image file name
   - `--conf 0.4` : YOLO confidence threshold
   - `--smooth 5` : smoothing window size (not used after Kalman implementation)
   - `--fps 5` : output video frame rate
   - `--model yolov8n.pt` : YOLO weights file

## Used libraries

- `numpy`
- `opencv-python`
- `ultralytics`
- `filterpy`

## System design decisions
- I have found the original dataset on KITTI, so i took into account other resembling projects as an example and some sort of milestone to compare with. 
- I did not focus on capturing all the points since the main focus is to fuse LIDAR data to real images of the cars, so I restricted the axis inputs by x and z thresholds. I took out the unnecessary points corresponding to ground, walls and etc. However there is still space to improve:  I would use ByteTrack Multi Object Tracking algo because of its consistency in tracking bounding boxes that eliminates risk of losing the previious object's id. But since we are using quite small dataset, such approach might be an overkill. Also, when "cars" appear to cluster in the same region of the image, there appears empty boxes floating over the objects, that overall does not affect to the performance, but still needs some fixes.

- The pipeline reads KITTI-style RGB frames and LiDAR `.bin` files in parallel.
- Calibration is parsed from `calib.txt` and used to project LiDAR points into the image plane. Also changed the formatting of the calib.txt for easier parsing of the transformations.
- YOLOv8 detects vehicles in the RGB image, and detections are filtered to car/bus/truck classes.
- LiDAR points are associated with each 2D detection bounding box to compute a 3D centroid.
- since objects are moving I used Kalman filter  per detection slot to smooth the estimated centroid over time. Also sliding average would work as well.
- A wireframe cuboid is built from the smoothed 3D centroid and projected back into image space.
- Output is written as an MP4 video with detection boxes, labels, and cuboid overlays.
