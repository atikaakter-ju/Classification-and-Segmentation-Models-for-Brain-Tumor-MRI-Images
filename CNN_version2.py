# -*- coding: utf-8 -*-
"""
Created on Wed Feb 23 12:20:43 2022

@author: dell
"""

# -*- coding: utf-8 -*-
"""
Created on Fri Feb 11 13:59:05 2022

@author: sas11
"""
import tensorflow as tf # Imports tensorflow
import tensorflow_addons as tfa
from tensorflow import keras
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Sequential
from tensorflow.keras import layers
from tensorflow.keras.layers import Dense, Activation, Flatten, Dropout, BatchNormalization,Embedding
from tensorflow.keras.layers import Conv2D, MaxPooling2D,LSTM,Bidirectional,Attention,Concatenate,MultiHeadAttention
from tensorflow.keras.layers import DepthwiseConv2D,Add, ReLU, GlobalAveragePooling2D, GlobalMaxPooling2D
from tensorflow.keras.layers import Activation,ActivityRegularization, AvgPool2D
from tensorflow.keras import regularizers, optimizers,losses
from tensorflow.keras.metrics import Recall,Precision,AUC,TruePositives,TrueNegatives,FalseNegatives,FalsePositives, SpecificityAtSensitivity,SensitivityAtSpecificity
from tensorflow.keras.metrics import CategoricalAccuracy, BinaryAccuracy
from tensorflow.keras.utils import plot_model
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd 
import matplotlib
import seaborn as sns
import sklearn
#import imblearn
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from glob import glob
from tensorflow_addons.metrics import F1Score
from keras import backend as K
import skimage.io
import skimage.color
import skimage.filters

train_image=[]
y_train=[]
test_image=[]
y_test=[]
img_shape = (240, 240, 3)
gr_shape=(240,240,1)
train_dir="aug_training"
test_dir="aug_testing"
Name = "CNN4"
rel_dirname = os.path.dirname(__file__)
    
def rgb2gray(rgb):
    return np.dot(rgb[...,:3], [0.2989, 0.5870, 0.1140])

def preproc(img):
    imga=np.asarray(img)
    gray = rgb2gray(imga)
    th=skimage.filters.unsharp_mask(gray,radius=100)
    thimg=th*gray 
    edge=skimage.filters.sobel(thimg)
    edge=np.array(edge)
    edge=edge/edge.max()
    edge=edge+gray
    nimg = edge/edge.max()
    nimg=nimg.reshape(gr_shape)
    return nimg


def blockincp(inp,filters):
    x = Conv2D(filters, 1, activation="relu",padding='same',use_bias=False)(inp)
    x = BatchNormalization(axis=1)(x)
    x = ReLU()(x)
    y = Conv2D(filters,3,activation="relu", padding='same',use_bias=False,)(inp)
    y = Conv2D(filters,3,activation="relu", padding='same',use_bias=False,)(y)
    y = BatchNormalization(axis=1)(y)
    y = Dropout(0.25)(y)
    z = Conv2D(filters, 5, activation="relu", padding='same',use_bias=False)(inp)
    z = BatchNormalization(axis=1)(z)
    output0 = layers.add([x,y,z,inp])
    return output0


def blockred(inp,filters):
    x = Conv2D(filters, 1, activation="relu",padding='same',use_bias=False)(inp)
    x = layers.MaxPooling2D(2)(x)
    x = BatchNormalization(axis=1)(x)
    x = ReLU()(x)
    
    y = Conv2D(filters,3,activation="relu", padding='same',use_bias=False,)(inp)
    y = Conv2D(filters,3,activation="relu", padding='same',use_bias=False,)(y)
    y = layers.MaxPooling2D(2)(y)
    y = BatchNormalization(axis=1)(y)
    y = Dropout(0.25)(y)
    z = Conv2D(filters, 5, activation="relu", padding='same',use_bias=False)(inp)
    z = layers.MaxPooling2D(2)(z)
    z = BatchNormalization(axis=1)(z)
    output1 = layers.add([x,y,z])
    return output1
    
for dirname in os.listdir(os.path.join(rel_dirname, train_dir)):
        for filename in glob(os.path.join(rel_dirname, train_dir+'/'+dirname+'/*.jpg')):
             img = image.load_img(os.path.join(rel_dirname, filename),target_size=img_shape)
             img = preproc(img)
             train_image.append(img)
             y_train.append(dirname)
x_train = np.array(train_image)
y_train = np.array(y_train)
y_train=to_categorical(y_train)
print(x_train.shape)
print(y_train.shape)


for dirname in os.listdir(os.path.join(rel_dirname, test_dir)):
        for filename in glob(os.path.join(rel_dirname, test_dir+'/'+dirname+'/*.jpg')):
             img = image.load_img(os.path.join(rel_dirname, filename),target_size=img_shape)
             img = preproc(img)
             test_image.append(img)
             y_test.append(dirname)
x_test = np.array(test_image)
y_test = np.array(y_test)
y_test=to_categorical(y_test)

print(x_test.shape)
print(y_test.shape)

inputs = keras.Input(shape=gr_shape, name="img")
x = layers.Conv2D(64, 3, activation="relu")(inputs)
x = layers.BatchNormalization(axis=-1)(x)
x = Dropout(0.2)(x)
x = layers.MaxPooling2D(2)(x)
x = layers.Conv2D(64, 3, activation="relu")(x)
x = layers.BatchNormalization(axis=-1)(x)
x = Dropout(0.2)(x)
x = layers.MaxPooling2D(2)(x)
block1= blockred(x, 128)
conv = layers.Conv2D(128, 3, activation="relu")(block1)
#conv = Attention()([conv,conv])
#block2 = blockincp(conv, 64)
conv = layers.Conv2D(256, 3, activation="relu")(conv)
#conv = Attention()([conv,conv])
block3= blockred(conv, 256)
conv = layers.Conv2D(256, 3, activation="relu")(block3)
#conv = Attention()([conv,conv])
#block4 = blockincp(conv, 256)
conv = layers.Conv2D(512, 3, activation="relu")(conv)
block5= blockred(conv, 512)
conv = layers.Conv2D(512, 1, activation="relu")(block5)
#conv = Attention()([conv,conv])
#fl = Flatten()(conv)
fl = GlobalAveragePooling2D()(conv)
x = layers.Dense(512, activation="relu")(fl)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(4,activation="softmax")(x)

model = keras.Model(inputs, outputs, name=Name)
model.summary()
metric = ['acc',Recall(),Precision(),AUC(),TruePositives(),TrueNegatives(),FalseNegatives(),FalsePositives()]
plot_model(model, to_file=Name+'.png',show_shapes= True , show_layer_names=True)
model.compile(optimizer= keras.optimizers.Adam(),  loss=keras.losses.CategoricalCrossentropy()
              , metrics=metric)
checkpoint_filepath = 'checkpointTumor.hdf5'
model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_filepath,
    save_weights_only=True,
    monitor='val_loss',
    mode='max',
    save_best_only=True)
from tensorflow.keras.callbacks import EarlyStopping
early_stopping = EarlyStopping(
    monitor='val_loss', 
    patience=20, 
    min_delta=0.001, 
    mode='min',
    restore_best_weights=True
)
history = model.fit(x_train, y_train, epochs=20, validation_data=(x_test, y_test), batch_size=64,verbose=1)

plt.plot(history.history['acc'])
plt.plot(history.history['val_acc'])
plt.title('Model accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Test'], loc='lower left')
plt.savefig(Name+'acc.png')
plt.show()

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Test'], loc='upper left')
plt.savefig(Name+'loss.png')
plt.show()

model.save(Name+'.h5')

pd.DataFrame.from_dict(history.history).to_csv(Name+'.csv',index=False)
