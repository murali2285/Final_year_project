import pandas as pd
import plotly.express as px
import joblib
import neattext.functions as nfx
import numpy as np
import streamlit as st
import requests
# try optional import for snscrape (avoid crash if incompatible)
try:
    import snscrape.modules.twitter as sntwitter
    HAS_SNSCRAPE = True
except Exception:
    sntwitter = None
    HAS_SNSCRAPE = False
from collections import Counter

# ----------------------------
# LOAD MODEL
# ----------------------------
model_candidates = ["text_emotion_model.pkl", "text_emotion.pkl", "model.pkl"]
pipe_lr = None
for p in model_candidates:
    try:
        pipe_lr = joblib.load(p)
        model_path = p
        break
    except FileNotFoundError:
        continue

if pipe_lr is None:
    st.error("Could not load model file. Keep your model (.pkl) in same folder.")
    st.stop()

# ----------------------------
# CLEAN TEXT
# ----------------------------
def clean_text_fn(text: str) -> str:
    t = text or ""
    try:
        t = nfx.remove_userhandles(t)
        t = nfx.remove_stopwords(t)
        t = nfx.remove_special_characters(t)
    except Exception:
        pass
    return t

# ----------------------------
# STREAMLIT SETTINGS
# ----------------------------
st.set_page_config(page_title="Real-Time Emotion Analyzer", page_icon="😊", layout="wide")
st.title("🌍 Real-Time Emotion Detection Dashboard")

menu = ["Text Emotion Analyzer", "Dataset Insights", "Live Social Media Analyzer"]
choice = st.sidebar.selectbox("Choose Feature", menu)

# ----------------------------
# 1️⃣ TEXT EMOTION ANALYZER
# ----------------------------
if choice == "Text Emotion Analyzer":
    st.subheader("🧠 Text Emotion Analyzer")
    user_text = st.text_area("Enter text, tweet, or message:", height=150)

    if st.button("🔍 Analyze Emotion"):
        if user_text.strip() == "":
            st.warning("Please enter some text before analyzing.")
        else:
            clean_text = clean_text_fn(user_text)
            prediction = pipe_lr.predict([clean_text])[0]
            st.success(f"Predicted Emotion: **{prediction.upper()}**")

            if hasattr(pipe_lr, "predict_proba"):
                proba = pipe_lr.predict_proba([clean_text])[0]
                df_proba = pd.DataFrame({
                    "Emotion": pipe_lr.classes_,
                    "Probability (%)": proba * 100
                }).sort_values(by="Probability (%)", ascending=False)
                st.bar_chart(df_proba.set_index("Emotion"))

# ----------------------------
# 2️⃣ DATASET INSIGHTS
# ----------------------------
elif choice == "Dataset Insights":
    st.subheader("📊 Dataset Insights")
    try:
        df = pd.read_csv("emotion_dataset_noisy.csv")
        st.dataframe(df.head())
        fig = px.histogram(df, x="emotion", title="Emotion Distribution", color="emotion")
        st.plotly_chart(fig, use_container_width=True)
    except FileNotFoundError:
        st.error("Dataset file not found. Please keep 'emotion_dataset_noisy.csv' in the folder.")

# ----------------------------
# 3️⃣ LIVE SOCIAL MEDIA ANALYZER (supports Twitter / YouTube / Instagram / Manual)
# ----------------------------
elif choice == "Live Social Media Analyzer":
    st.subheader("🌐 Real-Time Social Media Emotion Analyzer")

    source = st.radio("Select source", ["Twitter (snscrape)", "YouTube (API)", "Instagram (Graph API)", "Manual comments"])

    # common params
    limit = st.slider("Number of comments to analyze:", 10, 500, 50)
    analyze_btn = st.button("🔍 Fetch & Analyze")

    # helpers
    def analyze_texts(texts):
        dfc = pd.DataFrame({"Text": texts})
        dfc["Clean_Text"] = dfc["Text"].apply(clean_text_fn)
        try:
            dfc["Predicted_Emotion"] = dfc["Clean_Text"].apply(lambda t: pipe_lr.predict([t])[0])
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            return None
        return dfc

    def fetch_youtube_comments(api_key, video_id, max_results=100):
        comments = []
        url = "https://www.googleapis.com/youtube/v3/commentThreads"
        params = {"part": "snippet", "videoId": video_id, "key": api_key, "maxResults": 100, "textFormat": "plainText"}
        while len(comments) < max_results:
            r = requests.get(url, params=params, timeout=10)
            r.raise_for_status()
            data = r.json()
            for item in data.get("items", []):
                text = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
                comments.append(text)
                if len(comments) >= max_results:
                    break
            if "nextPageToken" in data and len(comments) < max_results:
                params["pageToken"] = data["nextPageToken"]
            else:
                break
        return comments

    def fetch_instagram_comments(access_token, media_id, max_results=100):
        comments = []
        # media_id can be an IG media id or /{ig-media-id}/comments Graph endpoint
        url = f"https://graph.facebook.com/v16.0/{media_id}/comments"
        params = {"access_token": access_token, "limit": 25}
        while len(comments) < max_results:
            r = requests.get(url, params=params, timeout=10)
            r.raise_for_status()
            data = r.json()
            for item in data.get("data", []):
                comments.append(item.get("text", ""))
                if len(comments) >= max_results:
                    break
            paging = data.get("paging", {})
            next_url = paging.get("next")
            if not next_url:
                break
            # follow next page url directly
            url = next_url
            params = {}
        return comments

    if source == "Twitter (snscrape)":
        if not HAS_SNSCRAPE:
            st.warning("Twitter scraping disabled — install/upgrade snscrape in your venv and restart the app.")
        else:
            query = st.text_input("Enter Twitter search query (e.g. #AI OR from:username):", value="#AI")
            if analyze_btn and query.strip():
                with st.spinner("Fetching tweets..."):
                    tweets = []
                    try:
                        for i, tweet in enumerate(sntwitter.TwitterSearchScraper(query).get_items()):
                            if i >= limit:
                                break
                            tweets.append(tweet.content)
                    except Exception as e:
                        st.error(f"Error fetching tweets: {e}")
                        tweets = []
                if tweets:
                    df_res = analyze_texts(tweets)
                    if df_res is not None:
                        st.dataframe(df_res.head(20))
                        counts = df_res["Predicted_Emotion"].value_counts().reset_index()
                        counts.columns = ["Emotion", "Count"]
                        counts["Percentage"] = counts["Count"] / counts["Count"].sum() * 100
                        st.plotly_chart(px.pie(counts, names="Emotion", values="Percentage", title="Emotion Distribution"), use_container_width=True)

    elif source == "YouTube (API)":
        st.markdown("YouTube API: provide a YouTube Data API v3 key and a video id or URL.")
        yt_key = st.text_input("YouTube API key", type="password")
        video_input = st.text_input("Video ID or URL (e.g. https://www.youtube.com/watch?v=VIDEO_ID)")
        def extract_video_id(s):
            if "v=" in s:
                return s.split("v=")[1].split("&")[0]
            if "youtu.be/" in s:
                return s.split("youtu.be/")[1].split("?")[0]
            return s.strip()
        if analyze_btn:
            if not yt_key or not video_input.strip():
                st.warning("Provide YouTube API key and video id/URL.")
            else:
                vid = extract_video_id(video_input)
                with st.spinner("Fetching YouTube comments..."):
                    try:
                        comments = fetch_youtube_comments(yt_key, vid, max_results=limit)
                    except Exception as e:
                        st.error(f"YouTube fetch error: {e}")
                        comments = []
                if comments:
                    df_res = analyze_texts(comments)
                    if df_res is not None:
                        st.dataframe(df_res.head(20))
                        counts = df_res["Predicted_Emotion"].value_counts().reset_index()
                        counts.columns = ["Emotion", "Count"]
                        counts["Percentage"] = counts["Count"] / counts["Count"].sum() * 100
                        st.plotly_chart(px.bar(counts, x="Emotion", y="Percentage", color="Emotion", title="Emotion Distribution (%)"), use_container_width=True)

    elif source == "Instagram (Graph API)":
        st.markdown("Instagram Graph API: provide an access token and a media id. (Requires Instagram Graph permissions)")
        ig_token = st.text_input("Instagram Graph API access token", type="password")
        media_id = st.text_input("IG media id (or endpoint id)")
        if analyze_btn:
            if not ig_token or not media_id.strip():
                st.warning("Provide Instagram access token and media id.")
            else:
                with st.spinner("Fetching Instagram comments..."):
                    try:
                        comments = fetch_instagram_comments(ig_token, media_id, max_results=limit)
                    except Exception as e:
                        st.error(f"Instagram fetch error: {e}")
                        comments = []
                if comments:
                    df_res = analyze_texts(comments)
                    if df_res is not None:
                        st.dataframe(df_res.head(20))
                        counts = df_res["Predicted_Emotion"].value_counts().reset_index()
                        counts.columns = ["Emotion", "Count"]
                        counts["Percentage"] = counts["Count"] / counts["Count"].sum() * 100
                        st.plotly_chart(px.pie(counts, names="Emotion", values="Percentage", title="Emotion Distribution"), use_container_width=True)

    elif source == "Manual comments":
        st.markdown("Paste comments (one per line) in the box below.")
        manual = st.text_area("Comments (one per line)", height=200)
        if analyze_btn:
            lines = [l.strip() for l in manual.splitlines() if l.strip()]
            if not lines:
                st.warning("Paste at least one comment.")
            else:
                df_res = analyze_texts(lines[:limit])
                if df_res is not None:
                    st.dataframe(df_res.head(20))
                    counts = df_res["Predicted_Emotion"].value_counts().reset_index()
                    counts.columns = ["Emotion", "Count"]
                    counts["Percentage"] = counts["Count"] / counts["Count"].sum() * 100
                    st.plotly_chart(px.bar(counts, x="Emotion", y="Percentage", color="Emotion", title="Emotion Distribution (%)"), use_container_width=True)
