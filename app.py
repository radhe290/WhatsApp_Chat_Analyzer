import streamlit as st
import preprocessor,helper
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import warnings
from io import BytesIO
import zipfile

# Suppress matplotlib emoji glyph warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
warnings.filterwarnings('ignore', message='.*Glyph.*missing from font.*')

st.sidebar.title("Whatsapp Chat Analyzer")

def decode_chat_bytes(bytes_data):
    encodings = ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1")
    last_error = None

    for encoding in encodings:
        try:
            return bytes_data.decode(encoding), encoding
        except UnicodeDecodeError as exc:
            last_error = exc

    raise UnicodeDecodeError(
        last_error.encoding,
        last_error.object,
        last_error.start,
        last_error.end,
        "Unable to decode uploaded chat file",
    )


def read_uploaded_chat(uploaded_file):
    bytes_data = uploaded_file.getvalue()

    if zipfile.is_zipfile(BytesIO(bytes_data)):
        with zipfile.ZipFile(BytesIO(bytes_data)) as chat_zip:
            text_files = [
                name for name in chat_zip.namelist()
                if name.lower().endswith(".txt") and not name.startswith("__MACOSX/")
            ]
            if not text_files:
                raise ValueError("No .txt chat file was found inside the uploaded ZIP.")

            chat_name = text_files[0]
            bytes_data = chat_zip.read(chat_name)
            data, encoding = decode_chat_bytes(bytes_data)
            return data, encoding, chat_name

    data, encoding = decode_chat_bytes(bytes_data)
    return data, encoding, uploaded_file.name


uploaded_file = st.sidebar.file_uploader("Choose a file", type=["txt", "zip"])
if uploaded_file is not None:
    try:
        data, encoding, chat_name = read_uploaded_chat(uploaded_file)
        st.sidebar.caption(f"Loaded {chat_name} using {encoding} encoding.")
        df = preprocessor.preprocess(data)
    except Exception as exc:
        st.error(f"Could not read this chat export: {exc}")
        st.stop()

    # fetch unique users
    user_list = df['user'].unique().tolist()
    if 'group_notification' in user_list:
        user_list.remove('group_notification')
    user_list.sort()
    user_list.insert(0,"Overall")

    selected_user = st.sidebar.selectbox("Show analysis wrt",user_list)

    # Date Range Filter for Sentiment Analysis
    st.sidebar.markdown("---")
    st.sidebar.subheader("📅 Date Range Filter")
    date_filter = st.sidebar.radio("Filter by:", ["All Time", "Custom Range"])
    
    df_filtered = df.copy()
    
    if date_filter == "Custom Range":
        # Convert date column to datetime if not already
        df['date'] = pd.to_datetime(df['date'])
        
        min_date = df['date'].min().date()
        max_date = df['date'].max().date()
        
        col1, col2 = st.sidebar.columns(2)
        with col1:
            start_date = st.date_input("From", min_date, min_value=min_date, max_value=max_date)
        with col2:
            end_date = st.date_input("To", max_date, min_value=min_date, max_value=max_date)
        
        # Filter dataframe based on date range
        df_filtered = df[(df['date'].dt.date >= start_date) & (df['date'].dt.date <= end_date)]
        
        st.sidebar.info(f"📊 Showing data from {start_date} to {end_date}")

    if st.sidebar.button("Show Analysis"):

        # Stats Area
        num_messages, words, num_media_messages, num_links = helper.fetch_stats(selected_user,df_filtered)
        st.title("Top Statistics")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.header("Total Messages")
            st.title(num_messages)
        with col2:
            st.header("Total Words")
            st.title(words)
        with col3:
            st.header("Media Shared")
            st.title(num_media_messages)
        with col4:
            st.header("Links Shared")
            st.title(num_links)

        # monthly timeline
        st.title("Monthly Timeline")
        timeline = helper.monthly_timeline(selected_user,df_filtered)
        fig,ax = plt.subplots()
        ax.plot(timeline['time'], timeline['message'],color='green')
        plt.xticks(rotation='vertical')
        st.pyplot(fig)

        # daily timeline
        st.title("Daily Timeline")
        daily_timeline = helper.daily_timeline(selected_user, df_filtered)
        fig, ax = plt.subplots()
        ax.plot(daily_timeline['only_date'], daily_timeline['message'], color='black')
        plt.xticks(rotation='vertical')
        st.pyplot(fig)

        # activity map
        st.title('Activity Map')
        col1,col2 = st.columns(2)

        with col1:
            st.header("Most busy day")
            busy_day = helper.week_activity_map(selected_user,df_filtered)
            fig,ax = plt.subplots()
            ax.bar(busy_day.index,busy_day.values,color='purple')
            plt.xticks(rotation='vertical')
            st.pyplot(fig)

        with col2:
            st.header("Most busy month")
            busy_month = helper.month_activity_map(selected_user, df_filtered)
            fig, ax = plt.subplots()
            ax.bar(busy_month.index, busy_month.values,color='orange')
            plt.xticks(rotation='vertical')
            st.pyplot(fig)

        st.title("Weekly Activity Map")
        user_heatmap = helper.activity_heatmap(selected_user,df_filtered)
        if user_heatmap.empty:
            st.info("Not enough data to generate the weekly activity heatmap.")
        else:
            fig,ax = plt.subplots()
            sns.heatmap(user_heatmap, ax=ax)
            st.pyplot(fig)

        # finding the busiest users in the group(Group level)
        if selected_user == 'Overall':
            st.title('Most Busy Users')
            x,new_df = helper.most_busy_users(df_filtered)
            fig, ax = plt.subplots()

            col1, col2 = st.columns(2)

            with col1:
                ax.bar(x.index, x.values,color='red')
                plt.xticks(rotation='vertical')
                st.pyplot(fig)
            with col2:
                st.dataframe(new_df)

        # WordCloud
        st.title("Wordcloud")
        df_wc = helper.create_wordcloud(selected_user,df_filtered)
        if df_wc is None:
            st.info("Not enough text data to generate a wordcloud.")
        else:
            fig,ax = plt.subplots()
            ax.imshow(df_wc)
            st.pyplot(fig)

        # most common words
        most_common_df = helper.most_common_words(selected_user,df_filtered)

        st.title('Most commmon words')
        if most_common_df.empty:
            st.info("Not enough text data to display common words.")
        else:
            fig,ax = plt.subplots()
            ax.barh(most_common_df[0],most_common_df[1])
            plt.xticks(rotation='vertical')
            st.pyplot(fig)

        # emoji analysis
        emoji_df = helper.emoji_helper(selected_user,df_filtered)
        st.title("Emoji Analysis")

        if emoji_df.empty:
            st.info("No emojis found in this chat.")
        else:
            col1,col2 = st.columns(2)

            with col1:
                st.dataframe(emoji_df)
            with col2:
                fig,ax = plt.subplots()
                # Use numeric labels instead of emoji characters to avoid font warnings
                top_emojis = emoji_df.head()
                labels = [f"Rank {i+1}" for i in range(len(top_emojis))]
                ax.pie(top_emojis[1], labels=labels, autopct="%0.2f%%")
                ax.set_title("Top 5 Emojis Distribution")
                st.pyplot(fig)

        # Mood Timeline
        st.header("😊😡 Mood Timeline (Happy vs Angry Weeks)")
        mood_df = helper.mood_timeline(selected_user, df_filtered)
        if not mood_df.empty:
            # Create mood color mapping
            mood_colors = {'Happy': 'green', 'Neutral': 'gray', 'Angry': 'red'}
            colors_list = [mood_colors[mood] for mood in mood_df['mood']]

            x_positions = range(len(mood_df))
            tick_step = max(1, len(mood_df) // 8)
            tick_positions = list(range(0, len(mood_df), tick_step))
            if tick_positions[-1] != len(mood_df) - 1:
                tick_positions.append(len(mood_df) - 1)

            def format_week_label(week):
                try:
                    return pd.Period(week, freq='W').start_time.strftime('%b %d\n%Y')
                except ValueError:
                    return str(week)
            
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.bar(x_positions, mood_df['sentiment'], color=colors_list, alpha=0.7, width=0.8)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
            ax.set_xticks(tick_positions)
            ax.set_xticklabels(
                [format_week_label(mood_df['week'].iloc[i]) for i in tick_positions],
                rotation=0,
                ha='center'
            )
            ax.tick_params(axis='x', labelsize=8)
            ax.margins(x=0.01)
            ax.set_ylabel('Sentiment Score')
            ax.set_xlabel('Week starting')
            ax.set_title('Weekly Mood Timeline')
            ax.grid(axis='y', alpha=0.2)
            
            # Add legend
            from matplotlib.patches import Patch
            legend_elements = [Patch(facecolor='green', alpha=0.7, label='Happy'),
                             Patch(facecolor='gray', alpha=0.7, label='Neutral'),
                             Patch(facecolor='red', alpha=0.7, label='Angry')]
            ax.legend(handles=legend_elements)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # Show mood distribution
            st.subheader("Mood Distribution")
            mood_counts = mood_df['mood'].value_counts()
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("😊 Happy Weeks", mood_counts.get('Happy', 0))
            with col2:
                st.metric("😐 Neutral Weeks", mood_counts.get('Neutral', 0))
            with col3:
                st.metric("😡 Angry Weeks", mood_counts.get('Angry', 0))
        else:
            st.info("Not enough data for mood timeline.")

        # ==================== HINGLISH NLP ANALYSIS ====================
        st.markdown("---")
        st.title("🇮🇳 Hinglish NLP Analysis")
        
        # 5. Hinglish Sentiment Distribution
        st.header("📈 Hinglish Sentiment Distribution")
        st.info("💡 Sentiment analysis optimized for Hindi, Hinglish, and code-mixed text")
        
        with st.spinner("Analyzing Hinglish sentiment..."):
            sentiment_dist = helper.get_sentiment_distribution(selected_user, df_filtered)
        
        if sentiment_dist['df'].empty:
            st.info("Not enough text data for Hinglish sentiment analysis.")
        else:
            # Sentiment metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("😊 Positive %", f"{sentiment_dist['Positive']:.1f}%")
            with col2:
                st.metric("😐 Neutral %", f"{sentiment_dist['Neutral']:.1f}%")
            with col3:
                st.metric("😞 Negative %", f"{sentiment_dist['Negative']:.1f}%")
            
            # Sentiment pie chart
            col1, col2 = st.columns([2, 1])
            with col1:
                sentiment_data = [
                    sentiment_dist['Positive'],
                    sentiment_dist['Neutral'],
                    sentiment_dist['Negative']
                ]
                sentiment_labels = ['Positive', 'Neutral', 'Negative']
                colors = ['#2ecc71', '#95a5a6', '#e74c3c']
                
                fig, ax = plt.subplots(figsize=(8, 5))
                wedges, texts, autotexts = ax.pie(
                    sentiment_data,
                    labels=sentiment_labels,
                    autopct='%1.1f%%',
                    colors=colors,
                    startangle=90,
                    textprops={'fontsize': 11}
                )
                ax.set_title('Hinglish Sentiment Distribution', fontsize=14, fontweight='bold')
                st.pyplot(fig)
            
            with col2:
                st.subheader("Top Sentiments")
                st.dataframe(sentiment_dist['df'][['user', 'sentiment_label', 'confidence']].head(10))
        
        # 6. Hinglish Sentiment Timeline
        st.header("📊 Hinglish Sentiment Timeline Over Time")
        
        with st.spinner("Generating sentiment timeline..."):
            sentiment_timeline_hinglish = helper.sentiment_over_time_hinglish(selected_user, df_filtered)
        
        if sentiment_timeline_hinglish.empty:
            st.info("Not enough data for sentiment timeline.")
        else:
            try:
                fig, ax = plt.subplots(figsize=(12, 5))
                
                ax.plot(sentiment_timeline_hinglish['only_date'], 
                       sentiment_timeline_hinglish['sentiment_score'], 
                       color='blue', linewidth=2, marker='o', markersize=4)
                
                ax.fill_between(sentiment_timeline_hinglish['only_date'], 
                               sentiment_timeline_hinglish['sentiment_score'], 0,
                               where=(sentiment_timeline_hinglish['sentiment_score'] > 0),
                               alpha=0.3, color='green', label='Positive')
                
                ax.fill_between(sentiment_timeline_hinglish['only_date'],
                               sentiment_timeline_hinglish['sentiment_score'], 0,
                               where=(sentiment_timeline_hinglish['sentiment_score'] <= 0),
                               alpha=0.3, color='red', label='Negative')
                
                ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
                ax.set_ylabel('Sentiment Score (-1 to +1)')
                ax.set_xlabel('Date')
                ax.legend()
                ax.grid(axis='y', alpha=0.2)
                plt.xticks(rotation=45)
                plt.tight_layout()
                st.pyplot(fig)
            except Exception as e:
                st.warning(f"Could not plot sentiment timeline: {str(e)}")
        
        # ==================== EMOTION ANALYSIS ====================
        st.markdown("---")
        st.title("😊 Emotion Analysis")
        st.info("💡 Detects emotions: Happy, Sad, Angry, Love, Excited, Neutral")
        
        with st.spinner("Analyzing emotions..."):
            emotion_dist = helper.get_emotion_distribution(selected_user, df_filtered)
        
        if emotion_dist.empty:
            st.info("Not enough text data for emotion analysis.")
        else:
            # Emotion distribution
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig, ax = plt.subplots(figsize=(10, 6))
                
                colors_emotion = {
                    'Happy': '#FFD700',
                    'Sad': '#4169E1',
                    'Angry': '#FF4500',
                    'Love': '#FF69B4',
                    'Excited': '#32CD32',
                    'Neutral': '#A9A9A9'
                }
                
                bar_colors = [colors_emotion.get(emotion, '#A9A9A9') for emotion in emotion_dist['Emotion']]
                
                ax.barh(emotion_dist['Emotion'], emotion_dist['Percentage'], color=bar_colors)
                ax.set_xlabel('Percentage (%)')
                ax.set_title('Emotion Distribution in Messages', fontsize=14, fontweight='bold')
                ax.grid(axis='x', alpha=0.2)
                
                # Add percentage labels on bars
                for i, (emotion, percentage) in enumerate(zip(emotion_dist['Emotion'], emotion_dist['Percentage'])):
                    ax.text(percentage + 0.5, i, f'{percentage:.1f}%', va='center')
                
                plt.tight_layout()
                st.pyplot(fig)
            
            with col2:
                st.subheader("Emotion Count")
                st.dataframe(emotion_dist[['Emotion', 'Count', 'Percentage']])
        
        # Emotion emoji mapping
        emotion_emoji_map = {
            'Happy': '😊',
            'Sad': '😢',
            'Angry': '😠',
            'Love': '❤️',
            'Excited': '🎉',
            'Neutral': '😐'
        }
        
        if not emotion_dist.empty:
            st.subheader("Emotion Summary")
            emotion_summary_cols = st.columns(len(emotion_dist))
            
            for idx, (col, row) in enumerate(zip(emotion_summary_cols, emotion_dist.itertuples())):
                emoji_icon = emotion_emoji_map.get(row.Emotion, '😐')
                with col:
                    st.metric(
                        f"{emoji_icon} {row.Emotion}",
                        f"{row.Count}",
                        f"{row.Percentage:.1f}%"
                    )

        # ==================== INSIGHTS ====================
        st.markdown("---")
        st.header("💡 Key Insights")
        
        try:
            # Generate insights
            if not sentiment_dist['df'].empty and not emotion_dist.empty:
                # Most common sentiment
                most_common_sentiment = sentiment_dist['df']['sentiment_label'].mode()[0] if len(sentiment_dist['df']) > 0 else 'Neutral'
                
                # Most common emotion
                most_common_emotion = emotion_dist.loc[emotion_dist['Percentage'].idxmax(), 'Emotion']
                
                # Sentiment trend
                if not sentiment_timeline_hinglish.empty:
                    recent_sentiment = sentiment_timeline_hinglish['sentiment_score'].iloc[-5:].mean()
                    earlier_sentiment = sentiment_timeline_hinglish['sentiment_score'].iloc[:5].mean()
                    
                    if recent_sentiment > earlier_sentiment:
                        trend_text = "📈 Getting more positive over time"
                    elif recent_sentiment < earlier_sentiment:
                        trend_text = "📉 Getting more negative over time"
                    else:
                        trend_text = "➡️ Sentiment is stable"
                else:
                    trend_text = "Not enough data for trend analysis"
                
                st.write(f"""
                **Summary:**
                - 🎯 Most common sentiment: **{most_common_sentiment}** ({sentiment_dist[most_common_sentiment.lower()]:.1f}%)
                - 🎭 Most common emotion: **{most_common_emotion}** ({emotion_dist.loc[emotion_dist['Emotion']==most_common_emotion, 'Percentage'].values[0]:.1f}%)
                - 📊 Sentiment trend: {trend_text}
                """)
        except Exception as e:
            st.info("Insights generation: Ensure you have selected a user and have sufficient chat data.")











