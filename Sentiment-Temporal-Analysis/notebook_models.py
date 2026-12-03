"""Shared model helpers for the original notebook experiments."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB

def unique_text(df, target):
    d = df.dropna(subset=['Text',target]).copy()
    d['_text_key'] = d.Text.astype(str).str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)
    d = d[d['_text_key'].ne('')]
    return d[d.groupby('_text_key')[target].transform('nunique').eq(1)].drop_duplicates('_text_key')

def compare_models(df):
    d = unique_text(df, 'Simple_Sentiment')
    xtrain, xtest, ytrain, ytest = train_test_split(d.Text, d.Simple_Sentiment, test_size=.2, random_state=42, stratify=d.Simple_Sentiment)
    models = {'Logistic Regression': LogisticRegression(max_iter=1000), 'Random Forest': RandomForestClassifier(n_estimators=100,random_state=42), 'Gradient Boosting': GradientBoostingClassifier(random_state=42), 'SVM': SVC(kernel='linear'), 'Naive Bayes': MultinomialNB()}
    try:
        from xgboost import XGBClassifier
        # Encode string targets for XGBoost only through a wrapper.
        from sklearn.base import BaseEstimator, ClassifierMixin
        from sklearn.preprocessing import LabelEncoder
        class EncodedXGB(ClassifierMixin, BaseEstimator):
            def fit(self,X,y):
                self.encoder_=LabelEncoder().fit(y)
                self.classes_=self.encoder_.classes_
                self.model_=XGBClassifier(n_estimators=80,n_jobs=2,random_state=42)
                self.model_.fit(X,self.encoder_.transform(y))
                self.feature_importances_=self.model_.feature_importances_
                return self
            def predict(self,X): return self.encoder_.inverse_transform(self.model_.predict(X).astype(int))
        models['XGBoost']=EncodedXGB()
    except ImportError:
        pass
    cv=StratifiedKFold(n_splits=min(3,int(ytrain.value_counts().min())),shuffle=True,random_state=42)
    results={}; fitted={}
    for name,model in models.items():
        pipe=make_pipeline(TfidfVectorizer(max_features=5000,ngram_range=(1,2)),model)
        scores=cross_val_score(pipe,xtrain,ytrain,cv=cv,scoring='accuracy',error_score='raise')
        pipe.fit(xtrain,ytrain)
        pred=pipe.predict(xtest)
        results[name]={'accuracy':accuracy_score(ytest,pred),'macro_f1':f1_score(ytest,pred,average='macro'),'cv_mean':scores.mean(),'cv_std':scores.std()}
        fitted[name]=pipe
    best=max(results,key=lambda n:results[n]['cv_mean'])
    pipe=fitted[best]
    return results,best,pipe[-1],pipe[0],ytest,pipe.predict(xtest)
