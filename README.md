# Lung cancer with COPD
### Tumor response, gas transfer and multimodal imaging

How often does a metabolic response coincide with reduced pulmonary reserve?
This project links central FDG-PET measurements to pretreatment diffusing
capacity (DLCO) and studies how missing measurements affect that estimate.
A separate longitudinal analysis follows changes in lung function.

## Reading the cohort

Of 108 eligible development participants, 57 had usable pretreatment DLCO.
Among those 57, 42 met the metabolic response criterion and 31 had DLCO
below 80% predicted. The overlap could range from 16 to 31 people based on
the totals alone. Linking both measurements identifies 25.

Pretreatment DLCO describes baseline reserve. Measuring a subsequent decline
requires observations at more than one time point.

## Where each measurement belongs

| Collection | Contribution |
| --- | --- |
| ACRIN 6668 | Paired uptake measurements, clinical variables and CT–PET examinations |
| NSCLC Radiogenomics | Unlabelled CT–PET pairs for spatial learning |
| 4D-Lung | Respiratory phases, tumor contours and repeat acquisitions |
| CT versus PET Ventilation Imaging | Independent regional ventilation reference |
| Radiotherapy and surgery workbooks | Longitudinal pulmonary function and external clinical comparisons |

The imaging model uses separate CT and FDG encoders. It pools features over
the lesion, five lobes and whole lung. Registered follow-up examinations
provide temporal targets. A joint readout relates follow-up uptake to
baseline reserve and masks missing DLCO measurements.

## Working with the collections

Use Python 3.14 from the `code` directory. Keep source records, derived
volumes and fitted parameters outside the project.

```sh
python -m pip install -r requirements.txt
python -B -m lung_twin.audit ../../inputs ../../aggregate.json --fetch
python -B -m lung_twin.archive ../../inputs ../../census.json
```

The first analysis collects the clinical forms, workbooks, imaging index and
structure sets. The second links eligible visits and fits the clinical
comparators in five participant folds, balancing site and DLCO availability.
The internal holdout stays separate from development.

### Preparing paired examinations

Place each examination in its own folder under `exams`, with single-frame
DICOM files in `CT` and `PT`. The reader identifies visits from series
metadata. It reads labels from the clinical forms.

- Record an explicit series choice in `review.json` with `"selected": true` when several pairings qualify.
- Supply a reviewed physical transform in `ct_to_pet.npy` for different frames or separate studies on the same eligible day.
- Include a verified `suv_factor` in the review when activity calibration requires external information.
- Store native-grid masks and the lesion box in `regions.npz`. Follow-up reviews can specify seven boolean `registered` flags in anatomical order.

```sh
python -B -m lung_twin.archive ../../inputs ../../linked --images ../../exams
python -B -m lung_twin.training ../../linked/roster.json ../../models
```

The archive creates a private roster and coverage summary. Whole-lung spatial
learning can use examinations without lesion localization. Subsequent stages
require localized images and reviewed temporal correspondence.

### Following respiratory changes

The weekly analysis orders visits by the CT dates referenced in the
structure sets. Each processed visit contains the two phase identifiers,
lung and lesion masks, voxel spacing and a displacement field. Baseline
visits also supply lobes, airway branches and image features. Later visits
supply coordinates in the baseline grid.

```sh
python -B -m lung_twin.longitudinal ../../visits ../../states.json --archive ../../inputs
```

## Project map

`observations.json` contains aggregate measurements. `claim_to_code.json`
connects the paper to the implementation. `engineering_choices.json`
documents preprocessing and training decisions. Public collection locations
are listed in `dataset_urls.txt`, with versions and attribution in
`source_register.json`.
