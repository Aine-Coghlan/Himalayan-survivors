# Himalayan-survivors

This is a machine learning project focused on predicting whether a climber survived their expedition in the Himalayas or not given a number of factors. The dataset source is The Himalayan Database.

The best model is random forest when it's parameters are set to n_estimators = 500, min_sample_leaf = 1 and class_weight = 'balanced'.
Its scores were:
    Accuracy: 0.987808988764045
    F1 Score: 0.631606741484089
    ROC-AUC: 0.8532507674612148

SETUP AND RUN INSTRUCTIONS
Clone this repo to your local device
In terminal --> python -m venv .venv
                .venv\Scripts\activate
                pip install -r requirements.txt
                jupyter notebook
Run 01_data_audit.ipynb, 02_baseline.ipynb, 03_model_comparasion.ipynb and finally 04_final_model.ipynb in order.


Prior to running each notebook for the first time, ensure that the line os.chdir("..") is not commented out as its necessary to change directories to find the scr/data folder. Comment it out if you want to run the notebook again as otherwise it'll move up a directory twice, resulting in errors.


DATA AUDIT
Irrelevant columns/columns that could result in data leakage have been removed. Some columns, such as mroute1,2+3 and mo2used/mo2none were merged together for better readability and accuracy.

Certain data quality errors were also handled. Such as incorrect data entry in yob and myear resulting in climbers being too old (116), too young (2) or not even born (-51). Any ages that were below 13 (youngest person to attempt to climb) or 80 (oldest person) were removed, to be filled in during preprocessing. Yob column was also removed to avoid contradicting ages.

After removing columns, replacing yob with age etc., There's 89000 rows and 30 columns. Most types are boolean/string (categorical). Two are numerical, age and myear. 5 features are missing values, the highest being mo2note which is an optional category. Age is missing 0.089, citizen 0.000079, residence 0.099, and occupation .34. These will be handled during pre-processing.

There are some duplicates after removing multiple columns, but they represent actual climbers who happen to have the exact same values as the number of duplicates prior to removing the columns is 0.

PRE-PROCESSING
The dataset is split into training and test sets in a stratified 80/20 split. Its stratified because the data's imbalanced and 98/99% of people survived the climb. The test data is hidden from the training data to prevent leakage.

During pre-processing, any missing numerical values were filled in using the median value of the column and categorical ones were just replaced with 'missing'. The median value was of the training set only to prevent leakage. 

EVALUATION DESIGN
In the dummy model, the model basically just chose the most frequent outcome for each climber (they survived). This lead to a 98% accuracy, a 49% F1 Score and an ROC-AUC score of 50. Which essentially means that the model got 98% of outcomes correct which looks good on its own but thats only because 98% of the climbers survived. The F1 Score is because it never guessed death for the climbers that died, so the precision isn't that great. The ROC-AUC score confirms its just guessing and isn't using features to determine the outcome.

In the logistic regression model, the accuracy is a little bit higher, as is the F-Score. The ROC-AUC is 28% higher which is good as it confirms this model is taking the different features into account. These accuracy results should increase with the more advanced models.

The gradient boosting performed the worst out of the trained models, expect for it's F1 score which was slightly higher than logistic regression's one. This is probably because it doesn't allow for class_weight = 'balanced' which results in it favouring the survival outcome more.

The Random Forest model performs the best out of all models built. But its still quite bad at correctly predicting the deaths. This could be improved by lowering the predictive threshold. 

Accuracy was chosen to compare the number of times a model correctly predicted the outcome but it was misleading due to the imbalance. F1 score was chosen because it takes both precision and recall into account. And ROC-AUC was chosen to find out the overall performance. ROC-AUC was the metric I looked at primarily when choosing the best model.

-----------------------------------------------------------------------------------------------------
|            |   DUMMY MODEL     | LOGISTIC REGRESSION | RANDOM FOREST      |    GRADIENT BOOSTING   |
|------------|-------------------|---------------------|---------------------------------------------|
|Accuracy    |0.9869662921348314 |0.9872471910112359   |0.987808988764045   |  0.9865168539325843    |
|F1 Score    |0.4967201990499887 |0.5258357107459363   |0.631606741484089   |  0.5521590087115137    |
|ROC-AUC     |      0.5          |0.7896761254789273   |0.8532507674612148  |  0.6940716320033289    |
-----------------------------------------------------------------------------------------------------


RESPONSIBLE-ML DISCUSSION
To protect climber's privacy when training the models, their first and last names were dropped. There's no identifying
information in the audited data, but there is in the original dataset. The model could cause harm to particular groups if
it unknownlingly created a bias around a certain demographic (someone's nationality for example). The potential for bias 
should be taken into account if someone was actually going to use this in a real-life scenario. It shouldn't be used for 
decision-making at all in the real world. Especially since it only correctly predicts deaths 17 percent of the time due to 
the class imbalance.

ERROR ANALYSIS
In terms of the random forest model, it performs poorly in terms of correctly predicting that someone died. There's still a 
bias within the model towards prediciting someone survived. This is because there's an imbalance within the dataset. 98% of 
people survived so the model is more prone to guessing a climber lived. The confusion matrix shows this as the model has 
close to 100% success rate for true negatives (correctly  guessed survival). But true positives (correctly guessed death) 
is 17%. If this was a model to be used in the real world this wouldn't be ideal as, in this scenario, it'd be better to 
guess someone died and be incorrect than predict they survived and be incorrect. 

ASSISTANCE DECLARATION
I used stack overflow and code included in the lecture slides to help me, particularly when creating the pipelines and models. I also looked at medium.com when trying to create and interpret the ROC-Curve correctly.