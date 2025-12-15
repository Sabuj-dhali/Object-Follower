# 🎯 Object Follower — Move Towards Motion  
A real-time **AI-powered motion detection and object tracking system** built using **OpenCV** and **Flask**, with a fully responsive and animated web dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Flask](https://img.shields.io/badge/Backend-Flask-orange)
![OpenCV](https://img.shields.io/badge/Computer_Vision-OpenCV-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

---

## 🚀 Overview

**Object Follower** is an interactive computer-vision project that **detects motion**, **tracks moving objects**, and **follows the target** using advanced OpenCV Tracking APIs (CSRT & KCF).  
It includes a dynamic and modern UI powered by Flask templates, animations, Bootstrap 5, and a smooth MJPEG live video preview.

Perfect for:
- 🔥 Robotics beginners  
- 🎥 Surveillance system demos  
- 🧠 AI learning projects  
- 🎓 College projects  
- 🤖 Computer vision experimentation  

---

## ✨ Features

### 🎥 Real-Time Camera Feed  
Live MJPEG streaming from your webcam directly in the dashboard.

### 🕵️ Motion Detection  
Detects movement using **MOG2 background subtraction** and contour tracking.

### 🎯 Object Tracking  
Automatically initializes OpenCV trackers:
- **CSRT** — high accuracy  
- **KCF** — high speed  

### 🔁 Auto-Recovery  
If the tracker loses the object, the system re-detects motion and reinitializes tracking automatically.

### 🖥️ Beautiful Responsive Dashboard  
Includes:
- Start/Stop camera controls  
- Tracker selection  
- Live status badge  
- Recording section (UI ready)  

### 🌗 Light/Dark Mode  
Persistent theme toggle built with CSS variables & JavaScript.

---

## 🏗️ Tech Stack

| Layer | Technology |
|-------|------------|
| Backend | Flask (Python) |
| Computer Vision | OpenCV, OpenCV-Contrib |
| Frontend | HTML5, Bootstrap 5, JS |
| UI Effects | IntersectionObserver, CSS animations |
| Streaming | MJPEG multipart stream |

---

## 📂 Project Structure

