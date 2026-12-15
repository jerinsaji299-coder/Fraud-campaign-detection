# paper_screenshots/

Figures for the conference paper (`Jerin_Saji_Conference_Paper.tex`, which is
itself self-contained and uses inline TikZ, so these are for a later version or
for slides, not for the committed `.tex`).

Every figure is regenerable. Nothing here is drawn by hand, and nothing is
typeset to look like output it is not.

## What each figure is made of

| file | made from | runs a model? |
|---|---|---|
| `fig4_pipeline.png` | source read verbatim by line range out of `backend/src/fraudcamp/`, beside the stdout of `capture/fig4_pipeline_run.py` | no — featurises **one window of the 1% sample** |
| `fig5_training_eval.png` | stdout of `capture/fig5_training_eval.py` | no — reads the committed CSVs in `docs/reference/` |
| `fig6_demo.png` | headless capture of the running app at `/campaigns/4` | no |
| `fig7_federated.png` | headless capture of the running app at `/results` | no |
| `fig8_project_structure.png` | stdout of `capture/fig8_tree.py` | no — `git ls-files` |
| `fig9_live_panel.png` | headless capture of the running app at `/live` | the panel scores a window live, from the **1% development bundle** |

Two figures carry sample-scale numbers and must be captioned as such:

- **fig4** featurises one 48 h window of `backend/data/sample/` (1% of the
  ledger). Its `(4594, 66)` matrix shape is a real shape of a real window; its
  row counts are not full-ledger counts. The full-ledger counts printed at the
  foot of the panel are read from `backend/artifacts/summary.json` and are
  labelled on the figure as not coming from that run.
- **fig9** is the live detection panel running on `artifacts/demo_panel/`,
  which `demo_manifest.json` records as built from `configs/local.yaml` — the
  1% sample. Its recall, alert and lead-time numbers are development checks,
  not results, exactly as the panel's own amber banner says.

`fig5`, `fig6` and `fig7` carry full-ledger figures only.

## Regenerating

```
python paper_screenshots/capture/build_figures.py      # fig4, fig5, fig8
```

and, with both servers up:

```
cd backend  && python -m uvicorn app.main:app --port 8000
cd frontend && npm run dev                              # http://localhost:5173
python paper_screenshots/capture/capture_app.py         # fig6, fig7, fig9
```

`build_figures.py` runs the sibling scripts with the project interpreter
(`backend/.venv`, or `$FRAUDCAMP_PYTHON`) and needs only Pillow itself, to trim
each rendered page down to its content. Without Pillow the figures are still
written, with whatever empty page is left over.

## Why these are rendered rather than captured from the desktop

A desktop screenshot would carry window titles, other tabs, notifications and
a home-directory path into a published image. Everything here is either an
HTML panel rendered by headless Chrome from repository text, or the app itself
rendered by headless Chrome in a throwaway profile with the light colour
scheme forced. No figure contains a path from the machine it was produced on.
The app never renders one: `artifacts_dir` is carried in the API type and
displayed nowhere.

## Print sizes

These are text-dense, and the font size they print at is fixed by how many
characters span the image, not by the pixel width:

| file | pixels | chars across | at 8.5 cm (one column) | at 17.8 cm (`figure*`) |
|---|---|---|---|---|
| `fig4_pipeline.png` | 6540 x 3793 | 165 | 2.4 pt | 5.1 pt |
| `fig5_training_eval.png` | 4200 x 3652 | 83 | 4.8 pt | 10.1 pt |
| `fig6_demo.png` | 3600 x 2584 | 154 | 2.6 pt | 5.5 pt |
| `fig7_federated.png` | 2328 x 1400 | 149 | 2.7 pt | 5.6 pt |
| `fig8_project_structure.png` | 4440 x 3417 | 91 | 4.4 pt | 9.2 pt |
| `fig9_live_panel.png` | 2200 x 1380 | 141 | 2.8 pt | 6.0 pt |

**Every one of them wants `figure*`.** Printed size is set by how many
characters span the image, not by its pixel width: at a column width of
8.5 cm, `8.5 / chars_across / 0.6` centimetres is the font size, so a figure
is legible in one column only if it is under about 50 characters wide. The
two that come closest, `fig5` and `fig8`, are 83 and 91. Resizing the image
does not change this; only cutting content does.
