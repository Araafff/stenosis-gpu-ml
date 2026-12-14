# Stenosis Non-Newtonian Effect Explorer (web app)

```bash
pip install -r requirements.txt
streamlit run app.py          # then open http://localhost:8501
```

| Tab | Content |
|---|---|
| Predict | Network E for a chosen narrowing, length and inlet speed, with the speed-only baseline, the CFD value and the 10 % verdict |
| Unseen-shape test | Leave-one-shape-out predictions for each of the 48 shapes |
| Flow contours | CFD velocity, viscosity, shear rate and pressure for both blood models, their difference, and wall shear stress (needs the optional field data in `../data/cases/`) |
| Model performance | Errors overall and per speed, effect of shape, cases near the 10 % threshold |
| Instant calculator | E for any narrowing and length in the tested range, with the computation time |

The app reads `../results/`. It evaluates the trained weights with NumPy
(`mlp_numpy.py`), which matches the PyTorch model to within 1e-5 percentage
points, so PyTorch is not required. The 600 dpi PNG export uses Kaleido, which
needs a Chrome or Chromium browser on the machine.
