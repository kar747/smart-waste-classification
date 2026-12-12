
# Dataset Information

## Dataset Name
TrashNet

## Source
https://github.com/garythung/trashnet

## Description
The TrashNet dataset contains images of six types of waste materials.

## Classes and Image Counts

| Class | Images |
|---|---:|
| Cardboard | 403 |
| Glass | 501 |
| Metal | 410 |
| Paper | 594 |
| Plastic | 482 |
| Trash | 137 |
| **Total** | **2527** |

## Preprocessing
- Images resized to 64 × 64 pixels.
- Images converted to RGB.
- Pixel values normalized to the range 0–1.

## Dataset Split

| Split | Images |
|---|---:|
| Training | 1768 |
| Validation | 379 |
| Testing | 380 |
| **Total** | **2527** |

The dataset was split using stratified sampling with random_state=42.

## Class Imbalance
The Trash class has fewer images than the other classes. This class imbalance may affect classification performance.
