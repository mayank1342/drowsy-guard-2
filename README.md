# DrowsyGuard 🚗💤

DrowsyGuard is a production-ready Flutter application that uses the front camera to detect driver drowsiness in real-time, working entirely offline using Google ML Kit face detection.

## Requirements

1. Flutter installed natively under `stable` channel.
2. Android Device (The current build is targeting Android natively with vibration + camera hardware sensors matching the spec). Android Emulators work but won't trigger real vibration unless passed through.

## How to Run
```bash
flutter pub get
flutter run
```

## IMPORTANT: Audio Setup
Be sure to replace `assets/alarm.mp3` with a real alarm audio file!
Because of `audioplayers` dependency, it will fail to read the dummy text bytes currently placed there. Just drag and drop an `.mp3` named `alarm.mp3` over it!

## Features
- **Offline ML Kit processing** (Privacy priority, runs seamlessly on device)
- **Vibration & Audio feedback**
- **History Metrics & Data tracking** using SharedPreferences
- **Battery & Perf optimizations**, utilizing processing gates and `FaceDetectorMode.accurate`
