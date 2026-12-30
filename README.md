# Pisces

Pisces estimates BMI, body fat percentage and weight from a photo of a face and your height. I built it to see how much a face says about body composition without a scale.

The results are estimates and have not been clinically validated. Don't use them to make health decisions.

[Open the site](https://e16163.github.io/pisces/). It sends the photo and face landmarks to a hosted copy of the backend.

## How it works

The page finds 468 face landmarks in the browser with MediaPipe and sends them to the backend with your height and photo. The API also takes age and sex, but the page doesn't ask for them and always sends 30 and "unknown". The backend estimates BMI in one of two ways:

- **ViT-H model.** A vision transformer fine-tuned on the VisualBMI dataset reads the photo, resized to 518×518. Its confidence value is always 85.
- **Face measurements.** If the model isn't loaded, the backend starts from a BMI of 24.5 and adjusts it by how far six face ratios are from average values. Confidence drops as the head turns away from the camera.

Both limit BMI to between 13 and 55. Weight comes from BMI and height. Body fat comes from a formula that uses BMI, age and sex.

## Run the backend

You need Python 3.10 or later.

```bash
pip install fastapi uvicorn numpy torch torchvision pillow
export WEIGHTS_PATH="/path/to/model.pt"
uvicorn main:app --host 0.0.0.0 --port 8000
```

The model definition is not in this repo. `main.py` imports it from `../face-to-bmi-vit/scripts`. Without that folder and the weights, the backend uses face measurements.

The page calls the hosted backend. To use your own, change the `/predict` URL in `index.html`.

## API

`POST /predict`

```json
{
  "landmarks": [[x, y, z], ...],
  "height": 175,
  "image_base64": "...",
  "age": 25,
  "sex": "male"
}
```

Height is in centimeters. The response includes `bmi`, `weight_kg`, `body_fat_pct`, `confidence`, `model_used`, `measurements` and `status`.

## Limits

- Lighting, camera angle and lens distortion change the result.
- The face has to point at the camera. Photos with too much head rotation are rejected.
- It can't tell muscle from fat.
