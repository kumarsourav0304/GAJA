# Replaying the confirmation rules

Both rules use the same captured frames and YOLO detections. In `config/settings.json`, `"confirmation_mode": "scene"` counts frames with any elephant. Setting it to `"track"` requires enough current-window observations of the same ByteTrack ID. Both require a positive current observation. Restart the application after changing this setting. Track IDs are local to a tracking session and reset with the detector.

Run the comparison from the project root using an environment with the packages from `requirements.txt`. Supply one trimmed encounter per positive clip, starting when the elephant is visible. Negative clips should contain no elephants.

```sh
.venv/bin/python python/compare_tracking.py --positive herd.mp4 grazing.mp4 --negative empty-road.mp4
```

The command prints the time of each rule’s first confirmation on the video timeline, missed positive encounters and false alert episodes per hour of negative footage. It reads videos locally and runs without a serial connection or SMS provider. Use `--sample-hz` to approximate a deployment processing rate and `--seconds` to limit the duration per clip. Omitting both processes every frame.

## Sample replay

The replay used the configured YOLO11l weights, 960 px input, TTA, a 0.35 confirmation confidence threshold and 3 observations in 5 frames. Both rules processed the same frames at approximately 3 samples per video second. The road excerpt covered seconds 28–32 of the source, with a distant herd visible among trees. All other excerpts began at the start of their sources.

| Recording | Duration | Frames analyzed | Scene first warning | Track first warning |
| --- | ---: | ---: | ---: | ---: |
| [Road crossing](https://commons.wikimedia.org/wiki/File:Elephants_crossing_road.webm) | 4 s | 12 | Missed | Missed |
| [Grazing in tall grass](https://commons.wikimedia.org/wiki/File:Elephants_Grazing_in_Ngorongoro.webm) | 4 s | 12 | 0.667 s | 0.667 s |
| [Feeding elephant](https://commons.wikimedia.org/wiki/File:African_Elephant_Feeding_in_a_Game_Park.webm) | 4 s | 13 | 0.640 s | 0.640 s |
| [OpenCV pedestrian sample](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi) | 12 s | 40 | No warning | No warning |

These short samples measure rule behavior on recorded footage. Field recall, operational false alerts per hour, identity switches across a herd and end-to-end warning latency still require labeled deployment footage and hardware timing.
