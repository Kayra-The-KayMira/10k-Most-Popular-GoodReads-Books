# Content-Based Book Recommendation System

SENG 413 Data Mining project. Recommends five books to a user with
TF-IDF and cosine similarity on the Goodbooks-10k dataset.

**Team:** Ayşenur Aktan, Ömer Kayra Dündar, Mehmet Umut Oğuzcan

## Setup
The CSV files are stored with Git LFS:

```
git lfs install
git clone https://github.com/Kayra-The-KayMira/10k-Most-Popular-GoodReads-Books.git
cd 10k-Most-Popular-GoodReads-Books
pip install -r requirements.txt
streamlit run gui/app.py
```

## Files
- `gui/`: recommendation engine and Streamlit interface
- `notebooks/`: dataset analysis, TF-IDF, evaluation and additional experiments
- `outputs/`: result tables and figures

## Results (1,000 users)
| Method | Precision@5 | Recall@5 | MAP@5 |
|---|---|---|---|
| Most popular | 0.1012 | 0.0336 | 0.0685 |
| Proposed | 0.2298 | 0.0785 | 0.1782 |

![Interface](outputs/figures/gui_screenshot.png)

Dataset: https://github.com/zygmuntz/goodbooks-10k
