# CardioRhythm | Cardiac Arrhythmia Detection

A bilingual (Persian / English) web platform that estimates the probability of cardiac arrhythmia from four ECG measurements. The model runs entirely in the browser, with no server.

**[فارسی](#فارسی)** | **[English](#english)**

![CardioRhythm](screenshots/fa.png)

---

## فارسی

سامانه‌ی تحت وب دوزبانه برای برآورد احتمال آریتمی قلبی از روی چهار شاخص نوار قلب.

### امکانات
- تحلیل تک‌بیمار با نشانگر احتمال، توضیح شاخص‌های مؤثر و چاپ گزارش
- تحلیل گروهی با فایل CSV و دریافت نتایج
- نمایش شماتیک و متحرک موج قلب
- صفحه‌ی روند کار و عملکرد مدل: ماتریس درهم‌ریختگی، منحنی ROC، اهمیت ویژگی‌ها و مقایسه‌ی الگوریتم‌ها

### روش
- **داده:** 5000 نمونه؛ 4000 برای آموزش و 1000 برای آزمون
- **انتخاب ویژگی:** حذف مرحله‌به‌مرحله؛ فاصله QT، دامنه موج P، وارونگی موج T و نسبت LF/HF باقی ماندند
- **مدل:** میانگین ۱۰ شبکه عصبی (MLP)، تنظیم‌شده با اعتبارسنجی متقاطع ۵ تکه

### نتایج روی داده‌ی آزمون
| دقت | حساسیت | ویژگی | ارزش اخباری مثبت | F1 | ROC AUC |
|---|---|---|---|---|---|
| 79.4% | 70.6% | 85.3% | 76.3% | 73.4% | 0.871 |

### اجرا
دیتاست در این مخزن قرار ندارد. برای دیدن سایت، `index.html` را در مرورگر باز کنید. برای آموزش، فایل داده را در `data/arrhythmia.xlsx` قرار دهید. برای آموزش دوباره‌ی مدل:

```bash
pip install -r requirements.txt
python src/train.py
```

### محدودیت‌ها
این پروژه آموزشی است و **وسیله‌ی پزشکی نیست**. منبع دیتاست مشخص نیست، ویژگی‌های آن به داده‌ی ساختگی شباهت دارد و مدل روی بیماران واقعی اعتبارسنجی نشده است.

---

## English

![English view](screenshots/en.png)

### Features
- Single-patient analysis with a probability gauge, the most influential measurements and a printable report
- Batch analysis of CSV files with downloadable results
- Animated schematic ECG trace
- Workflow and model report: confusion matrix, ROC curve, feature importance, algorithm comparison

### Method
- **Data:** 5,000 samples; 4,000 for training, 1,000 for testing
- **Feature selection:** backward elimination kept QT interval, P-wave amplitude, T-wave inversion and LF/HF ratio
- **Model:** average of 10 MLP networks, tuned with 5-fold cross-validation

Cross-validated AUC: 0.890 with these four features, 0.882 with ten cardiac features, 0.831 with all twenty.

### Test set results
| Accuracy | Sensitivity | Specificity | Precision | F1 | ROC AUC |
|---|---|---|---|---|---|
| 79.4% | 70.6% | 85.3% | 76.3% | 73.4% | 0.871 |

### Run
The dataset is not included in this repository. Open `index.html` in a browser to use the site. To retrain, place the file at `data/arrhythmia.xlsx`.

```bash
pip install -r requirements.txt
python src/train.py                # train and rebuild the site
python src/train.py --site-only    # rebuild the site only
```

### Project structure
```
index.html          website (generated)
data/               place the dataset here (not included)
src/train.py        training, evaluation, site build
src/template.html   website source
src/vazirmatn*      Vazirmatn font (SIL Open Font License)
model/              trained model, weights and metrics
screenshots/        README images
```

### Limitations
Educational project, **not a medical device**. The dataset has no stated source, its statistics resemble synthetic data, and the model has not been validated on real patients.
