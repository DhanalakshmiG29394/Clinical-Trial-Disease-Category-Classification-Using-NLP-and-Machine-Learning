import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(
    page_icon="🏥",
    page_title="Clinical Trial Disease Category Classification",
    layout="wide")

st.title("🏥 Clinical Trial Disease Category Classification")
st.caption("Classifying clinical trial summaries into appropriate disease categories")

#================ LOAD NLP MODEL ================================

file_path = r"E:\python _practice\.venv\.venv\Project4\clinical_trial_nlp_model.pkl"


@st.cache_resource

def load_model():
    with open(file_path, 'rb') as f:

        artifacts = pickle.load(f)

    return artifacts
artifacts = load_model()


tfidf = artifacts['tfidf']
le = artifacts['label_encoder']
model = artifacts['model']


#==========================Load Dataset===========================


@st.cache_data
def load_data():
    return pd.read_csv(r"C:\Users\Dhanalakshmi\Desktop\GUVI PRACTICE\Projects\Project 5\eda_clinical.csv")

df = load_data()

#==================================#Data set overview================================


st.subheader("Dataset Overview")

col1, col2, col3, col4, col5, col6, col7 = st.columns(7)

col1.metric("Total Trials", f"{len(df):}")
col2.metric("Conditions", f"{df["conditions"].nunique():}")
col3.metric("Overall Status", f"{df['overall_status'].nunique():}")
col4.metric("Average minimum age", round(df["minimum_age"].mean(), 1))
col5.metric("Average maximum age", round(df["maximum_age"].mean(), 1))
col6.metric("Study Type", f"{df['study_type'].nunique():}")
col7.metric("Phase", f"{df['phase'].nunique():}")

#===========================Navigating tabs==========================================

tab1, tab2, tab3 = st.tabs(["Dataset", "EDA", "Category Classification"])

with tab1:
    st.subheader("Clinical Trial EDA Data")
    st.dataframe(df, use_container_width=True)
    st.write("Dataset Shate:", df.shape)

    
with tab2:

    st.subheader("Top ten Interventions Visualisation")

    top_interventions = df['interventions'].value_counts().head(10)

    fig, ax=plt.subplots(figsize = (10, 8))
    sns.barplot(x =top_interventions.values, y = top_interventions.index, ax=ax)
    ax.set_title("Top 10 clinical Interventions")
    ax.set_xlabel("Number of Interventions")
    ax.set_ylabel("Interventions")
    ax.tick_params(axis='x', rotation = 90)
    st.pyplot(fig)
    plt.close(fig)


    st.subheader("Top Ten Clinical Conditions")


    top_conditions = df['conditions'].value_counts().head(10)
    fig, ax=plt.subplots(figsize=(10, 8))
    sns.barplot(x = top_conditions.values, y= top_conditions.index, ax=ax)
    ax.set_title("Top 10 Clinical conditions")
    ax.set_xlabel("Number of Trials")
    ax.set_ylabel("Conditions")
    st.pyplot(fig)
    plt.close(fig)


    st.subheader("Study Type vs. Overall Status Visualisation")

    fig, ax=plt.subplots(figsize=(8, 6))
    sns.countplot(data = df, x= 'study_type', hue = 'overall_status', ax=ax)
    ax.set_title("Study Type Vs Overall Status")
    ax.tick_params(axis= "x",rotation = 90)
    ax.set_xlabel('Study Type')
    ax.set_ylabel('Number of Studies')
    ax.legend(title='Overall Status', bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Study Type Distribution Visualization")

    fig, ax=plt.subplots(figsize=(5,8))
    sns.countplot(data= df, x = 'study_type', ax=ax)
    ax.set_title("Distribution of study type")
    ax.set_xlabel("Study Type")
    ax.set_ylabel("Count")
    ax.tick_params(axis ="x", rotation=90)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Phase vs. Overall Status visualisation")

    fig, ax=plt.subplots(figsize=(15, 8))
    sns.countplot(data =df, x = 'phase', hue = 'overall_status', ax=ax)
    ax.set_title('Clinical trial phase vs Overall status')
    ax.tick_params(axis='x', rotation =45)
    ax.set_xlabel('phase')
    ax.set_ylabel('Number of Studies')
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Healthy Table Visualization")

    healthy_table = pd.crosstab([df['phase'], df['healthy_volunteers']], df['overall_status'])
    fig, ax=plt.subplots(figsize = (14, 8))
    sns.heatmap(healthy_table, annot = True, fmt ='d', cmap ='coolwarm', ax=ax)
    ax.set_title('Phase vs Healthy Volunteers vs Overall Status')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


    st.subheader("Categorical Plot")
    g = sns.catplot(data=df,x='study_type',hue='overall_status',col='sex',kind='count',height=5,aspect=1)

    g.set_xticklabels(rotation=45)
    g.fig.suptitle('Study Type vs Overall Status by Sex', y=1.05)
    st.pyplot(g.fig)
    plt.close(g.fig)

with tab3:

    st.subheader("🏥 Categorical Classification")


    user_input = st.text_area("Enter Clinical Trial Brief Summary", placeholder="Example: Clinical trial for diabetes treatment...")

    if st.button("Get Category"):

        
        input_tfidf = tfidf.transform([user_input])

        if user_input.strip():

            # Convert input text into TF-IDF features
            input_tfidf = tfidf.transform([user_input])

            # Predict encoded disease category
            prediction = model.predict(input_tfidf)

            # Convert encoded label into original category
            result = le.inverse_transform(prediction)

            st.subheader("Classified Disease Category")

            st.success(f"Predicted Category: {result[0]}")

            result_df = pd.DataFrame({
                "Predicted Disease Category": result
            })

            st.dataframe(
                result_df,
                use_container_width=True
            )

            st.success("Disease category classified successfully!")

        else:

            st.warning("Please enter a clinical trial description.")































































































