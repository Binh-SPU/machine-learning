# Applied machine learning portfolio

This repository collects end-to-end machine learning experiments across supervised learning, unsupervised learning, association mining, reinforcement learning, natural language processing, deep learning, and dimensionality reduction. Each project follows a consistent workflow: define the problem and data, fit and compare models, and interpret results with an emphasis on generalization and business relevance.

---

<details>
<summary><strong>1) Data preprocessing</strong></summary>

This stage is treated as shared infrastructure across projects rather than a standalone deliverable. Standard steps—train/test splits, scaling, encoding, and leakage-aware pipelines—are applied where needed in the notebooks below and are not summarized as a separate numbered project.

</details>

<details>
<summary><strong>2) Regression — power plant electrical output</strong></summary>

**Dataset.** The tabular records include ambient and operational variables commonly associated with a combined-cycle power plant: **AT** (ambient temperature), **V** (exhaust vacuum), **AP** (ambient pressure), **RH** (relative humidity), and **PE** (net hourly electrical energy output), the regression target. The goal is to predict **PE** from the four input features.

**Model comparison (test R²).** Higher is better.

| Model | Test R² |
| --- | --- |
| Multiple linear regression | 0.933 |
| Polynomial regression | 0.946 |
| Support vector regression (SVR) | 0.948 |
| Decision tree | 0.923 |
| Random forest | 0.962 |
| XGBoost | **0.969** |

**Conclusion.** **XGBoost** achieves the strongest hold-out fit, followed by Random Forest and SVR, indicating that non-linear structure and ensemble effects are important for this plant. Linear and polynomial models remain competitive, while a single decision tree is the weakest, consistent with high variance and limited extrapolation. For production, **XGBoost** (or Random Forest) is the primary candidate; simpler models are useful for interpretability and baseline checks.

</details>

<details>
<summary><strong>3) Classification — binary outcome from customer and account features</strong></summary>

**Dataset.** The examples are framed as a **binary classification** task on a mix of demographic, product, and behavioral fields (e.g., credit score, geography, tenure, balance, churn-related labels). The objective is to predict whether a customer-associated outcome (e.g., **churn / exit**) occurs from the observed features.

**Model comparison (test accuracy).** Higher is better.

| Model | Test accuracy |
| --- | --- |
| Logistic regression | 0.947 |
| k-Nearest Neighbors | 0.947 |
| Support vector machine (linear) | 0.942 |
| Kernel SVM | 0.953 |
| Naive Bayes | 0.942 |
| Decision tree | 0.959 |
| Random forest | 0.936 |
| XGBoost | **0.978** |

**Conclusion.** **XGBoost** delivers the best accuracy, with **decision tree** and **kernel SVM** as strong alternatives. **KNN** and **logistic regression** tie in the mid-high band, suitable when speed and interpretability matter. **Random forest** underperforms in this run, which can happen with default hyperparameters or class imbalance handling; it remains a reasonable candidate after tuning. Overall, **gradient-boosted trees** are the strongest default for this tabular setting.

</details>

<details>
<summary><strong>4) Clustering — customer segments by spending behavior</strong></summary>

**Dataset.** Mall-style customer records with **age**, **annual income**, and **spending score** (and related fields) support segmentation into groups that differ in spending intensity and life stage.

**Methods.** Both **k-means** and **hierarchical clustering** support **k = 5** segments.

**Suggested segment labels based on the k-means graph.**

| Segment | Working name | Typical interpretation |
| --- | --- | --- |
| 1 | **Balanced** | Mid income and mid spending; core, steady customers. |
| 2 | **High-value** | Higher spending score; key revenue drivers and loyalty targets. |
| 3 | **Young** | Often younger profiles with evolving income and engagement. |
| 4 | **High-earner, restrained** | High income but relatively low or selective spend. |
| 5 | **Value** | More price-sensitive customers with lower effective spend. |

![K-means customer segments](./Colab%20Notebooks/4%29%20Clustering/Cluster%20Kmean.png)

**Conclusion.** **Five clusters** give a coherent story: **Balanced**, **High-value**, **Young**, **High-earner restrained**, and **Value** segments. **K-means** and **hierarchical** agreement on **k = 5** increases confidence in that granularity. Use **k-means** for scalable scoring and **hierarchical** for dendrogram-based narrative; align marketing and inventory strategies to each segment’s profile.

</details>

<details>
<summary><strong>5) Association rule learning — market basket recommendations</strong></summary>

**Dataset.** Each row represents a **shopping transaction** (basket of items). The aim is to discover **frequent itemsets** and **association rules** (antecedent → consequent) with measurable support, confidence, and lift.

**5.1 Apriori — systematic recommendations.** Rules with **high lift** indicate that buying the antecedent is associated with a stronger-than-random increase in buying the consequent. Strong rules can drive **cross-sell bundles**, **shelf placement**, and **cart recommendations** (e.g., “customers who buy A also buy B”). The top rules by lift highlight **complementary food pairings** (e.g., dairy or specialty items paired with spreads or staples); merchandising can promote these in the same aisle or promotion.

**5.2 Eclat — frequent itemsets.** **Eclat** emphasizes **frequent itemsets** (support-focused ordering). The largest frequent sets describe **stable product baskets** suitable for **core bundle** or **subscription box** design. Together, Apriori (rule-oriented) and Eclat (set-oriented) support both **directional recommendations** and **inventory of popular combinations**.

**Illustrative top itemsets by lift (from `nlargest`):**

| Left-hand side       | Right-hand side   | Support  | Confidence | Lift   |
| ---                  | ---               | ---      | ---        | ---    |
| fromage blanc        | honey             | 0.003200 | 0.272727   | 6.2180 |
| light cream          | chicken           | 0.004266 | 0.285714   | 5.2787 |
| parmesan cheese      | frozen vegetables | 0.003066 | 0.234694   | 5.1475 |
| frozen vegetables    | tomatoes          | 0.009199 | 0.201754   | 5.0278 |
| shrimp               | frozen vegetables | 0.006266 | 0.222749   | 4.8855 |

**Conclusion.** Use **lift-ranked rules** (such as the pairs in the table above) for targeted recommendations and **high-support itemsets** for broad basket and stocking decisions.

</details>

<details>
<summary><strong>6) Reinforcement learning — online ad selection (CTR)</strong></summary>

**Dataset.** The log records **simulated click-through outcomes** for multiple ads (each “round” or row corresponds to a reward for choosing one of several arms). The **reward** is whether the user clicks (1) or not (0). The objective is to **maximize cumulative reward** by learning which ad performs best over time.

**Policy comparison.** **Upper Confidence Bound (UCB)** explores optimistically using confidence bounds; **Thompson Sampling** maintains a Bayesian belief over each arm’s success rate and samples from those beliefs. On this ten-ad dataset both algorithms quickly concentrate on the **same best-performing ad (the ad with the highest empirical CTR, often labelled Ad 4 in the histogram)**, with **Thompson Sampling** typically achieving a higher cumulative reward.

**Conclusion.** For multi-armed bandit ad selection with binary rewards, **Thompson Sampling** is the preferred default here; **UCB** remains a strong deterministic alternative when interpretability of exploration bonuses is important, and in both cases the learnt policy focuses on the **single best ad** identified from interaction data.

</details>

<details>
<summary><strong>7) Natural language processing — restaurant review sentiment</strong></summary>

**Dataset.** **Restaurant reviews** in text form with binary sentiment (positive vs negative). The task is to predict sentiment from raw text.

**Model.** A **bag-of-words** representation (tokenized vocabulary counts or TF-style weighting) feeds a classical classifier.

**Performance.** **Bag-of-words model test accuracy: 0.776.**

**Conclusion.** Lexical frequency features capture enough signal for **~78% accuracy**, which is reasonable for a sparse BoW baseline. Gains typically come from **n-grams**, **TF-IDF**, **stop-word handling**, **lemmatization**, and **neural or transformer embeddings** if the product requires higher precision or recall on a specific class.

</details>

<details>
<summary><strong>8) Artificial neural networks — tabular churn and image classification</strong></summary>

### 8.1 Artificial neural network (ANN) — bank churn prediction

**Dataset.** **Churn Modeling**–style tabular data: customer demographics, account activity, and product usage, with a binary label **Exited** (whether the customer left the bank). The goal is **predictive churn risk** for retention campaigns.

**Methodology.** Features are standardized for numerical stability. A **fully connected feedforward network** (input → dense hidden layers with ReLU → sigmoid output) is trained with **Adam** and **binary cross-entropy**. The training set is used to minimize loss; **accuracy** on the held-out set tracks generalization.

**Training protocol.** The model is trained for **100 epochs** (full passes over the training data). This gives the optimizer many iterations to reduce loss; early epochs show rapid gain, while later epochs refine decision boundaries. The reported **test set accuracy is 0.866**, indicating that the network captures **non-linear interactions** between features (e.g., balance and tenure) that linear models may miss.

**Interpretation.** **86.6% accuracy** is a solid baseline for a **small, tabular** ANN with default architecture; improvements include **class-weighting** if churn is rare, **dropout**, **regularization**, **architecture search**, and **threshold tuning** on precision–recall for the business cost of false negatives vs false positives.

**Conclusion.** The ANN is **fit for production experimentation** alongside tree-based models; compare **ROC** and **calibration** before deploying churn scores.

### 8.2 Convolutional neural network (CNN) — cats vs dogs

**Dataset.** **Labeled images** of **cats** and **dogs** split into **training** and **test** folders (binary class). The task is **image-level classification**.

**Process.**  
1. **Data loading:** `ImageDataGenerator` (or equivalent) reads from directory structure, **resizes** to a fixed input (e.g., **64×64**), and applies **batching**.  
2. **Augmentation (training only):** horizontal flip, zoom, shear, and rescaling to **reduce overfitting** and improve robustness.  
3. **Architecture:** **Convolution → pooling** stacks extract spatial patterns; **flatten** → **dense** layers map features to a **binary sigmoid** output.  
4. **Training:** **Adam** optimizer, **binary cross-entropy**, metrics include **training** and **validation accuracy** per epoch.

**Performance.** During training (e.g., **25 epochs**), **training accuracy** rises toward the high 80–90% range while **validation accuracy** peaks around **~0.80–0.81** in the best epochs, with some late-epoch **overfitting** (training continues to improve while validation plateaus or dips). That pattern is typical for small CNNs on natural images without heavy augmentation or transfer learning.

**Conclusion.** The CNN **learns meaningful visual features** for cats vs dogs; for higher accuracy, **deeper networks**, **more epochs with early stopping**, **stronger augmentation**, or **pretrained backbones** (e.g., ResNet, EfficientNet) are natural next steps.

</details>

<details>
<summary><strong>9) Dimensionality reduction — wine chemical profiles and customer structure</strong></summary>

**Dataset.** The **Wine** dataset encodes **chemical measurements** of wine samples (e.g., alcohol, malic acid, phenols, color) and **class labels** for cultivar or region. The analytical goal is to **compress** high-dimensional chemistry into **low-dimensional structure** for visualization and downstream modeling, and to relate **latent groups** to **customer or product positioning** when used as a segmentation story.

**9.1 Principal component analysis (PCA)** — **Linear** orthogonal directions of maximum variance. PCA reveals **global spread** of samples (e.g., alcohol vs acidity axes) and is ideal for **2D/3D scatterplots** and **noise reduction** before clustering.

**9.2 Linear discriminant analysis (LDA)** — **Supervised** projection that **separates known classes** (e.g., wine types). LDA is often **more class-separated** than PCA for the same number of components when labels are trustworthy.

**9.3 Kernel PCA (KPCA)** — **Non-linear** manifold embedding via the kernel trick; useful when clusters are **not linearly separable** in the original space.

**Conclusion.** Use **PCA** for **exploratory** and **unsupervised** structure, **LDA** when **maximizing class separation** is the goal, and **Kernel PCA** when **non-linear** geometry matters. Together they support **interpretable 2D views** of wine chemistry and **informed customer or product grouping** when paired with domain labels.

</details>

---

## Acknowledgment

This portfolio was developed as part of a hands-on machine learning curriculum. **Credit:** Kirill Eremenko, Hadelin de Ponteves, the SuperDataScience Team, Ligency, and the Udemy course *Machine Learning A-Z* — used as structured learning material; **implementation, analysis, and reporting here are the author’s own.**
