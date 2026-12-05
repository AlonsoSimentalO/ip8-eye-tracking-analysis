# Dataset checkout

Install Git LFS and run git lfs pull in the authorized checkout.

The Rebecca TSV is stored as a lossless gzip and restores to Rebecca/Meier_R_2017_Experiment_Data_Export.tsv. Use tools/restore_rebecca_reference.py. The original TSV SHA-256 is d8842c0dc427172581302b3f82a6db51e7a64b32f601aec1a1fd2d16762b4423.


Restore the source exports from the authorized checkout after LFS hydration:

```powershell
python tools/restore_rebecca_reference.py
```

The command checks the SHA-256 digest and preserves any existing original.
Survey files are organized by study in the corresponding `survey_data/`
trees. The combined SurveyMonkey archive remains in the source workspace.
The checked-in data use the original IP8 relative paths once restored.
For datasets and analytical input roles, see [the data guide](../docs/data/README.md).
