====================================
Regression and Classification models
====================================

*Expand this section appropriately to describe the models you build*. **Any papers or AI tools used to assist you in creating your models should be described here and referenced appropriately.**

Risk Class Prediction Models
============================

All Zero Risk
-------------

This model assumes all unlabeled flood risk data is near zero risk (band 1, the modal class), which is the modal class for the data set, which is strongly unbalanced. This is a baseline model to compare against. While it achieve a moderately good accuracy, it is not a useful model for risk prediction, and has little skill.

Random Forest Classifier
-------------

This model can handle multi classification naturally, and can handle overfitting problem. So it is suitable for predicting the flood risk class. This model has the best performance among all models. 

XGB Regressor
------------------

This model also helps prevent overfitting problem, but the performance is not as good as the Random Forest one. Further tuning may help refine its applicability even further.


Histric Flooding Prediction Models
=============================

All False
------------------

This model assigns all unlabeled data the value False, indicating no historical flooding. Similar to the "All Zero Risk" model, it provides a simple reference point for evaluating the skill of more advanced models.

Random Forest Classifier
------------------

This model uses the Random Forest algorithm to classify historic flooding data into risk categories. It helps to handle imbalanced datasets as the historic flooding data is highly imbalanced. This model performs better than others, achieving a higher recall while maintaining a balanced F1-score. Further tuning may help refine its applicability even further.

XGB Classifier
------------------

This model is also suitable to handel imbalanced data. This model performs well, but the f1 score is a little bit lower than random forest classifier.


House Price Prediction Models
=============================

All England median
------------------

This model assumes all unlabeled house price data is the median house price for England. This is a baseline model to compare against. While it achieve a moderately good accuracy, it is not a useful model for risk prediction, and has little skill.

XGB Regressor
------------------

During the training process for this model, an outlier handling procedure was introduced to reduce the impact of extreme values on predictions. While the model achieves the lowest RMSE score, there is still room for improvement in real-world applications.


Local Authority Prediction Models
=============================

All NaN
------------------

This simplistic model assigns NaN to all entries for local authority predictions, serving as a trivial benchmark.

Random Forest Classifier
------------------

This model effectively utilizes the Random Forest algorithm for classification at arbitrary locations. This model performs great with high accuracy.
