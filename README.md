<p align="center">
  <img src="docs/images/hero.png" alt="Kibo-RPC 6: flying Astrobee on the ISS" width="100%">
</p>

<p align="center">
  <img alt="challenge" src="https://img.shields.io/badge/challenge-Kibo--RPC%206th-222222?style=flat-square">
  <img alt="robot" src="https://img.shields.io/badge/robot-Astrobee-222222?style=flat-square">
  <img alt="vision" src="https://img.shields.io/badge/vision-OpenCV%20%2B%20YOLOv8-222222?style=flat-square">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-222222?style=flat-square">
</p>

<p align="center">
  <b>Code that flies NASA's Astrobee robot inside the ISS Kibo module: patrol, recognise items, report, and return to the target.</b><br>
  Entry for the 6th Kibo Robot Programming Challenge (JAXA).
</p>

---

## Why this exists

The Kibo Robot Programming Challenge gives student teams a real robot to program: Astrobee, a free-flying cube that works inside the Japanese Kibo module of the International Space Station. Teams write an Android app against the Kibo-RPC API, test it in simulation, and the best runs fly on orbit.

The 6th round is a treasure hunt. Astrobee visits four areas, recognises the items laid out in each, reports what it found, then has to identify the target item an astronaut shows it and return to photograph the area that holds it. Every move has to be safe and every recognition counts toward the score.

## How it works

![One run: patrol four areas, detect items, report, see the target, fly back. Diagram by the author.](docs/images/mission.png)

1. **Patrol.** Astrobee moves to a fixed pose for each of the four areas. Moves are wrapped in a retry loop so one failed `moveTo` does not end the run.
2. **Aim.** At each area it turns the camera toward the AR tag before taking an image.
3. **Recognise.** Items are detected either by OpenCV template matching against reference images, or by a YOLOv8 model exported to TensorFlow Lite and run on the robot.
4. **Report.** For each area it reports the landmark item and how many were found (`setAreaInfo`), then signals the end of the patrol.
5. **Find the target.** The astronaut shows the target item. Astrobee recognises it, looks up which area it was seen in, flies back to that pose and takes the target snapshot.

## Features

- **Two vision paths.** `TeerathapFrameWork.java` uses template matching with a tunable threshold (0.7 by default). `YourServicewithTensorFlowLite.java` runs the YOLOv8 detector (`best.tflite`).
- **Eleven item classes:** crystal, emerald, treasure box, coin, compass, coral, fossil, key, letter, shell and diamond. Crystal, emerald and diamond are the treasure items.
- **Training notebook.** `Train_Kibo_YoloV8.ipynb` trains YOLOv8s on a Roboflow dataset (500 epochs, 800 px) and exports it.
- **Logging for debugging.** Each area's detections are written to a CSV log alongside the Android logcat output.

## Quickstart

1. Install the Kibo-RPC development environment and simulator from the official Kibo-RPC site.
2. Copy one of the service files into the sample APK project as `YourService.java` in `jp.jaxa.iss.kibo.rpc.sampleapk`.
3. For the TFLite version, put `best.tflite` in the app's assets.
4. Build the APK and run it in the simulator.

To retrain the detector, open the notebook in Colab with a GPU and set `ROBOFLOW_API_KEY` in the environment first.

## Repository layout

```
TeerathapFrameWork.java            mission logic + OpenCV template matching
YourServicewithTensorFlowLite.java mission logic + YOLOv8 TFLite detector
mainYourservice.java, 70pt.java    earlier versions of the service
Train_Kibo_YoloV8.ipynb            YOLOv8 training and export
best.pt, best.tflite               trained detector weights
```

## Limitations and next steps

- Patrol poses are fixed coordinates. A pose estimate from the AR tag would make aiming more reliable.
- Template matching is sensitive to scale and lighting, which is why the YOLO path exists.
- Detection metrics from training are not recorded in this repository yet.

## Credits

Built by Teerathap Yaisungnoen. Kibo-RPC is organised by JAXA. Astrobee is a NASA robot. Competition manuals are available from the official Kibo-RPC website and are not redistributed here.

## License

[MIT](LICENSE)
