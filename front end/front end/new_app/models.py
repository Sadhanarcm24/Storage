from django.db import models
from django.db import models

# Create your models here.
from django.db import models

# Create your models here.
from django.db import models


import numpy as np
import pickle

import json
from PIL import Image


# Testing phase
lr = pickle.load(open(r"C:\Users\sadhu\Music\code\front end\front end\lr_news.pkl", 'rb'))
svm= pickle.load(open(r"C:\Users\sadhu\Music\code\front end\front end\svm_news.pkl", 'rb'))


tfidf_feature = pickle.load(open(r"C:\Users\sadhu\Music\code\front end\front end\tfidf.pkl", 'rb'))


def predict(text,algo): 
	text = [text]
	filter_text = tfidf_feature.transform(text)
	print(filter_text.shape)
	if algo=='lr':
		y_pred=lr.predict(filter_text)
		return y_pred[0]
	else:
		y_pred=svm.predict(filter_text)
		return y_pred[0]

