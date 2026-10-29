# SIDDHA dataset audit

* Source rows: **6,523,260** ({'phone': 3265049, 'watch': 3258211})
* Subjects: **51** (IDs 0-50)
* Activities: **18**; unknown codes: none
* Effective sampling: median dt = 0.0500 s (**20.00 Hz**), dt range [0.0500, 0.0500] s
* Max deviation of any timestamp from the 0.05 s grid: 2.84e-14 s
* Duplicate timestamps: 0; discontinuities (>1.5 dt): 0; NaNs: 0
* Recording durations: min 179.55 s, median 179.80 s, max 180.05 s
* Subject-activity pairs with both phone and watch: **900 / 918**
* Subjects with all 18 activities paired: 38

## Subject-activity pairs without paired phone+watch data

|   subject | activity   | activity_name          | status     |
|----------:|:-----------|:-----------------------|:-----------|
|         7 | J          | Eating Pasta           | watch_only |
|         9 | B          | Jogging                | watch_only |
|        16 | B          | Jogging                | missing    |
|        16 | F          | Typing                 | watch_only |
|        18 | O          | Playing Catch (Tennis) | missing    |
|        37 | C          | Stairs                 | phone_only |
|        37 | J          | Eating Pasta           | phone_only |
|        38 | H          | Eating Soup            | phone_only |
|        38 | O          | Playing Catch (Tennis) | phone_only |
|        39 | L          | Eating Sandwich        | phone_only |
|        40 | C          | Stairs                 | phone_only |
|        40 | E          | Standing               | phone_only |
|        41 | Q          | Writing                | watch_only |
|        42 | C          | Stairs                 | missing    |
|        42 | F          | Typing                 | missing    |
|        43 | I          | Eating Chips           | watch_only |
|        44 | L          | Eating Sandwich        | watch_only |
|        49 | M          | Kicking (Soccer)       | phone_only |

## Per-activity counts

| activity   |   phone |   watch | activity_name          |   n_subjects_paired |   paired_samples |   max_windows |
|:-----------|--------:|--------:|:-----------------------|--------------------:|-----------------:|--------------:|
| A          |  183388 |  183404 | Walking                |                  51 |           183345 |          1787 |
| B          |  176198 |  179814 | Jogging                |                  49 |           176157 |          1715 |
| C          |  179793 |  172616 | Stairs                 |                  48 |           172562 |          1680 |
| D          |  183393 |  183397 | Sitting                |                  51 |           183344 |          1786 |
| E          |  183388 |  179812 | Standing               |                  50 |           179747 |          1750 |
| F          |  176203 |  179816 | Typing                 |                  49 |           176153 |          1715 |
| G          |  183396 |  183411 | Brushing Teeth         |                  51 |           183349 |          1785 |
| H          |  183387 |  179817 | Eating Soup            |                  50 |           179752 |          1750 |
| I          |  179792 |  183413 | Eating Chips           |                  50 |           179751 |          1750 |
| J          |  179780 |  179810 | Eating Pasta           |                  49 |           176142 |          1715 |
| K          |  183394 |  183412 | Drinking from Cup      |                  51 |           183349 |          1785 |
| L          |  179784 |  179817 | Eating Sandwich        |                  49 |           176150 |          1715 |
| M          |  183397 |  179823 | Kicking (Soccer)       |                  50 |           179761 |          1751 |
| O          |  179793 |  176217 | Playing Catch (Tennis) |                  49 |           176157 |          1715 |
| P          |  183394 |  183412 | Dribbling (Basketball) |                  51 |           183350 |          1786 |
| Q          |  179787 |  183405 | Writing                |                  50 |           179742 |          1750 |
| R          |  183389 |  183406 | Clapping               |                  51 |           183339 |          1786 |
| S          |  183393 |  183409 | Folding Clothes        |                  51 |           183343 |          1786 |
