# ChestAI — Thorax X-Ray Analyzer

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Place your model file in the same folder as app.py:
   ```
   chest_app/
   ├── app.py
   ├── model_DAMI.keras   ← put it here
   ├── requirements.txt
   └── templates/
       └── index.html
   ```

3. Run the server:
   ```
   python app.py
   ```

4. Open your browser and go to:
   ```
   http://localhost:5000
   ```

## Usage

1. Upload a chest X-ray image (PNG/JPG)
2. Paste the radiology findings text (temuan) — optional but improves accuracy
3. Click "Analyze X-Ray"
4. View per-class probabilities and diagnosis

## Classes

| Label           | Description       |
|-----------------|-------------------|
| Masalah_Jantung | Heart Problem     |
| Infeksi_Paru    | Lung Infection    |
| Cairan_Paru     | Pleural Effusion  |
| Kerusakan_Paru  | Lung Damage       |
| Normal          | Normal            |

## Notes
- For research/educational purposes only
- Not a substitute for professional medical diagnosis
