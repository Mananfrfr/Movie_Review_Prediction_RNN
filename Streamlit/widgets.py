import streamlit as st
import pandas as pd
import numpy as np

st.title("Streamlit Text Input")


name=st.text_input("Enter your name:")

age=st.slider("Select your age:",0,100,25)

st.write(f"Your age is {age}.")
if name:
    st.write(f"Hello,{name}")


options=['python','java','c++','javascript']
choice=st.selectbox("Choose your fav language",options)
st.write(f"Your selected choice is {choice}")

data={
    "Name":["Jhon","Jane","Jake","Jill"],
    "Age":[28,24,35,40],
    "City":["New York","Los Angeles","Chicago","Houstan"]
}
df=pd.DataFrame(data)

st.write(df)

