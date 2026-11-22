# Data

`ck/` holds 41 releases of 11 open-source Java projects from the PROMISE repository (Jureczko and Madeyski, 2010). Each row is a Java class described by 20 static code metrics (the CK suite plus size and complexity metrics). The `bug` column is the number of post-release defects linked to the class. A class is labelled defective when `bug > 0`.

The files were taken from the DefectData collection (Tantithamthavorn), folder `inst/extdata/terapromise/ck`, without changes.

Reference: M. Jureczko and L. Madeyski, "Towards identifying software project clusters with regard to defect prediction," PROMISE 2010.

`release_stats.csv` is produced by `scripts/describe_data.py`.