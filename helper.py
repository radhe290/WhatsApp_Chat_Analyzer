from urlextract import URLExtract
from wordcloud import WordCloud
import pandas as pd
from collections import Counter
import emoji
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from deep_translator import GoogleTranslator
import re
import warnings
warnings.filterwarnings('ignore')

# Hinglish NLP - Transformers for multilingual sentiment analysis
try:
    from transformers import pipeline
    # Initialize zero-shot classification for sentiment (lightweight model)
    hinglish_sentiment_pipeline = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
        device=-1  # CPU only for lightweight execution
    )
    HINGLISH_SUPPORT_AVAILABLE = True
except Exception as e:
    HINGLISH_SUPPORT_AVAILABLE = False
    print(f"Note: Hinglish NLP support not fully available: {e}")

extract = URLExtract()
analyzer = SentimentIntensityAnalyzer()

# Initialize translator for Hinglish support
try:
    translator = GoogleTranslator(source='auto', target='en')
except:
    translator = None

def detect_hindi_chars(text):
    """Detect if text contains Hindi/Devanagari characters"""
    hindi_pattern = re.compile(r'[\u0900-\u097F]')
    return bool(hindi_pattern.search(str(text)))

def translate_to_english(text):
    """Translate Hindi/Hinglish text to English for better sentiment analysis"""
    if pd.isna(text) or text == '<Media omitted>\n':
        return text
    
    text_str = str(text).strip()
    if not text_str or len(text_str) < 3:
        return text_str
    
    # Only translate if text contains Hindi characters (not all text)
    if detect_hindi_chars(text_str) and translator:
        try:
            # Skip translation for very long text
            if len(text_str) > 500:
                return text_str
            translated = translator.translate(text_str)
            return translated if translated else text_str
        except Exception as e:
            # If translation fails, return original text
            return text_str
    return text_str

def fetch_stats(selected_user,df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    # fetch the number of messages
    num_messages = df.shape[0]

    # fetch the total number of words
    words = []
    for message in df['message']:
        words.extend(message.split())

    # fetch number of media messages
    num_media_messages = df[df['message'] == '<Media omitted>\n'].shape[0]

    # fetch number of links shared
    links = []
    for message in df['message']:
        links.extend(extract.find_urls(message))

    return num_messages,len(words),num_media_messages,len(links)

def most_busy_users(df):
    x = df['user'].value_counts().head()
    df = round((df['user'].value_counts() / df.shape[0]) * 100, 2).reset_index().rename(
        columns={'index': 'name', 'user': 'percent'})
    return x,df

def create_wordcloud(selected_user,df):

    f = open('stop_hinglish.txt', 'r')
    stop_words = f.read()

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    temp = df[df['user'] != 'group_notification']
    temp = temp[temp['message'] != '<Media omitted>\n']
    # Ensure messages are strings to avoid pandas `.str` accessor errors
    temp = temp.copy()
    temp['message'] = temp['message'].fillna('').astype(str)

    def remove_stop_words(message):
        y = []
        for word in message.lower().split():
            if word not in stop_words:
                y.append(word)
        return " ".join(y)

    wc = WordCloud(width=500,height=500,min_font_size=10,background_color='white')
    temp['message'] = temp['message'].apply(remove_stop_words)
    corpus = temp['message'].str.cat(sep=" ").strip()
    if not corpus:
        return None

    df_wc = wc.generate(corpus)
    return df_wc

def most_common_words(selected_user,df):

    f = open('stop_hinglish.txt','r')
    stop_words = f.read()

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    temp = df[df['user'] != 'group_notification']
    temp = temp[temp['message'] != '<Media omitted>\n']

    words = []

    for message in temp['message']:
        for word in message.lower().split():
            if word not in stop_words:
                words.append(word)

    most_common_df = pd.DataFrame(Counter(words).most_common(20))
    return most_common_df

def emoji_helper(selected_user,df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    emojis = []
    for message in df['message']:
        emojis.extend([c for c in message if emoji.is_emoji(c)])

    emoji_df = pd.DataFrame(Counter(emojis).most_common(len(Counter(emojis))))

    return emoji_df

def monthly_timeline(selected_user,df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    timeline = df.groupby(['year', 'month_num', 'month']).count()['message'].reset_index()

    time = []
    for i in range(timeline.shape[0]):
        time.append(timeline['month'][i] + "-" + str(timeline['year'][i]))

    timeline['time'] = time

    return timeline

def daily_timeline(selected_user,df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    daily_timeline = df.groupby('only_date').count()['message'].reset_index()

    return daily_timeline

def week_activity_map(selected_user,df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df['day_name'].value_counts()

def month_activity_map(selected_user,df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df['month'].value_counts()

def activity_heatmap(selected_user,df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    user_heatmap = df.pivot_table(index='day_name', columns='period', values='message', aggfunc='count').fillna(0)

    return user_heatmap


# Sentiment Analysis Functions

def get_sentiment_score(text):
    """Get sentiment score for a single message using VADER with Hinglish support"""
    if pd.isna(text) or text == '<Media omitted>\n':
        return 0
    
    try:
        # Translate Hinglish/Hindi to English for better sentiment analysis
        translated_text = translate_to_english(text)
        scores = analyzer.polarity_scores(str(translated_text))
        return scores['compound']  # -1 (negative) to +1 (positive)
    except Exception as e:
        # If sentiment analysis fails, return neutral
        return 0

def sentiment_over_time(selected_user, df):
    """Analyze sentiment trend over time (daily aggregation)"""
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    
    temp = df[df['user'] != 'group_notification'].copy()
    
    # Filter out media messages
    temp = temp[temp['message'] != '<Media omitted>\n']
    
    if temp.empty or len(temp) == 0:
        return pd.DataFrame()
    
    # Calculate sentiment for each message (without translation for speed)
    try:
        temp['sentiment'] = temp['message'].apply(lambda x: get_sentiment_score(x) if pd.notna(x) else 0)
    except Exception as e:
        print(f"Error calculating sentiment: {e}")
        return pd.DataFrame()
    
    # Ensure only_date column exists
    if 'only_date' not in temp.columns and 'date' in temp.columns:
        temp['only_date'] = pd.to_datetime(temp['date']).dt.date
    
    # Group by date and calculate average sentiment
    sentiment_timeline = temp.groupby('only_date')['sentiment'].mean().reset_index()
    
    return sentiment_timeline

def user_sentiment_analysis(df):
    """Analyze average sentiment per user"""
    temp = df[df['user'] != 'group_notification'].copy()
    temp['sentiment'] = temp['message'].apply(get_sentiment_score)
    
    # Group by user and calculate average sentiment
    user_sentiment = temp.groupby('user')['sentiment'].mean().sort_values(ascending=False).reset_index()
    user_sentiment.columns = ['User', 'Avg Sentiment']
    
    return user_sentiment

def toxicity_detection(selected_user, df):
    """Detect toxic/aggressive messages using keyword matching"""
    # Comprehensive toxicity keyword list
    toxic_keywords = [
        'hate', 'stupid', 'idiot', 'dumb', 'fool', 'loser', 'pathetic', 
        'trash', 'garbage', 'worst', 'terrible', 'awful', 'horrible',
        'shut up', 'shut your', 'kill', 'die', 'dead', 'annoying',
        'disgusting', 'ugly', 'fat', 'useless', 'worthless'
    ]
    
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    
    temp = df[df['user'] != 'group_notification'].copy()
    
    def is_toxic(message):
        if pd.isna(message) or message == '<Media omitted>\n':
            return False
        message_lower = str(message).lower()
        return any(keyword in message_lower for keyword in toxic_keywords)
    
    temp['is_toxic'] = temp['message'].apply(is_toxic)
    
    total_messages = len(temp)
    toxic_count = temp['is_toxic'].sum()
    toxic_percentage = (toxic_count / total_messages * 100) if total_messages > 0 else 0
    
    # Get toxic messages for display
    toxic_messages = temp[temp['is_toxic']][['user', 'message', 'date']].head(10)
    
    return toxic_count, toxic_percentage, toxic_messages

def mood_timeline(selected_user, df):
    """Analyze mood over weeks using sentiment + emoji analysis"""
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    
    temp = df[df['user'] != 'group_notification'].copy()
    temp['sentiment'] = temp['message'].apply(get_sentiment_score)
    
    # Define happy and angry emojis
    happy_emojis = ['😀', '😃', '😄', '😁', '😊', '😍', '🥰', '😂', '🤣', '❤️', '💕', '💖', '🎉', '👍', '✨']
    angry_emojis = ['😠', '😡', '🤬', '😤', '💢', '👎', '😒', '🙄', '😑', '💔', '😢', '😭', '😞']
    
    def count_mood_emojis(message):
        if pd.isna(message):
            return 0, 0
        happy_count = sum(1 for char in str(message) if char in happy_emojis)
        angry_count = sum(1 for char in str(message) if char in angry_emojis)
        return happy_count, angry_count
    
    temp[['happy_emoji', 'angry_emoji']] = temp['message'].apply(
        lambda x: pd.Series(count_mood_emojis(x))
    )
    
    # Create week column
    temp['week'] = pd.to_datetime(temp['date']).dt.to_period('W').astype(str)
    
    # Aggregate by week
    weekly_mood = temp.groupby('week').agg({
        'sentiment': 'mean',
        'happy_emoji': 'sum',
        'angry_emoji': 'sum'
    }).reset_index()
    
    # Classify mood based on sentiment and emoji counts
    def classify_mood(row):
        sentiment = row['sentiment']
        happy = row['happy_emoji']
        angry = row['angry_emoji']
        
        if sentiment > 0.2 or happy > angry * 2:
            return 'Happy'
        elif sentiment < -0.2 or angry > happy * 2:
            return 'Angry'
        else:
            return 'Neutral'
    
    weekly_mood['mood'] = weekly_mood.apply(classify_mood, axis=1)
    
    return weekly_mood


# ==================== HINGLISH NLP FUNCTIONS ====================

def analyze_hinglish_sentiment(message):
    """
    Analyze sentiment of Hinglish/multilingual messages using transformers.
    Returns: (sentiment_label, confidence_score)
    Sentiment labels: 'Positive', 'Negative', 'Neutral'
    """
    if pd.isna(message) or message == '<Media omitted>\n':
        return 'Neutral', 0.0
    
    text_str = str(message).strip()
    if not text_str or len(text_str) < 3:
        return 'Neutral', 0.0
    
    try:
        # Translate to English if contains Hindi characters
        if detect_hindi_chars(text_str) and translator:
            try:
                text_str = translator.translate(text_str)
            except:
                pass  # Use original text if translation fails
        
        # Use transformers for sentiment classification
        if HINGLISH_SUPPORT_AVAILABLE:
            candidate_labels = ["positive", "negative", "neutral"]
            result = hinglish_sentiment_pipeline(
                text_str[:512],  # Limit to 512 chars for performance
                candidate_labels,
                multi_class=False
            )
            
            # Extract sentiment label and score
            sentiment_label = result['labels'][0].capitalize()
            confidence = float(result['scores'][0])
            
            return sentiment_label, confidence
        else:
            # Fallback to VADER
            scores = analyzer.polarity_scores(text_str)
            compound = scores['compound']
            
            if compound >= 0.05:
                return 'Positive', scores['pos']
            elif compound <= -0.05:
                return 'Negative', scores['neg']
            else:
                return 'Neutral', scores['neu']
                
    except Exception as e:
        # Fallback to VADER on any error
        try:
            scores = analyzer.polarity_scores(str(message))
            compound = scores['compound']
            
            if compound >= 0.05:
                return 'Positive', scores['pos']
            elif compound <= -0.05:
                return 'Negative', scores['neg']
            else:
                return 'Neutral', scores['neu']
        except:
            return 'Neutral', 0.0


def analyze_emotion(message):
    """
    Analyze emotion of messages using keyword-based detection.
    Returns emotion label: 'Happy', 'Sad', 'Angry', 'Love', 'Excited', 'Neutral'
    """
    if pd.isna(message) or message == '<Media omitted>\n':
        return 'Neutral'
    
    text_lower = str(message).lower()
    
    # Emotion keywords
    happy_keywords = ['happy', 'good', 'great', 'awesome', 'wonderful', 'fantastic', 'amazing',
                      'love', 'haha', 'hehe', '😊', '😄', '😁', '😃', 'yay', 'yay!', 'nice']
    sad_keywords = ['sad', 'bad', 'terrible', 'awful', 'horrible', 'disappointed', 'cry', 
                    'tears', 'upset', '😢', '😭', '😞', 'sorry', 'pain', 'miss']
    angry_keywords = ['angry', 'angry', 'mad', 'hate', 'annoyed', 'irritated', 'frustrated',
                      'angry', 'damn', 'pissed', 'furious', '😠', '😡', '😤', 'stupid', 'idiot']
    love_keywords = ['love', 'adore', 'romance', 'romantic', 'sweetheart', 'honey', 'baby',
                     '❤️', '💕', '💖', '💝', 'kiss', 'hug']
    excited_keywords = ['excited', 'thrilled', 'pumped', 'can\'t wait', 'amazing', 'awesome',
                        '🎉', '🎊', 'wow', 'omg', 'OMG', 'yes!', 'yeah!', 'brilliant']
    
    # Count keyword occurrences
    happy_count = sum(1 for kw in happy_keywords if kw in text_lower)
    sad_count = sum(1 for kw in sad_keywords if kw in text_lower)
    angry_count = sum(1 for kw in angry_keywords if kw in text_lower)
    love_count = sum(1 for kw in love_keywords if kw in text_lower)
    excited_count = sum(1 for kw in excited_keywords if kw in text_lower)
    
    # Determine dominant emotion
    emotion_scores = {
        'Happy': happy_count,
        'Sad': sad_count,
        'Angry': angry_count,
        'Love': love_count,
        'Excited': excited_count
    }
    
    max_emotion = max(emotion_scores, key=emotion_scores.get)
    
    # Return neutral if no emotion detected
    if emotion_scores[max_emotion] == 0:
        return 'Neutral'
    
    return max_emotion


def get_sentiment_distribution(selected_user, df):
    """
    Calculate sentiment distribution percentages (Positive, Negative, Neutral).
    Returns a dictionary with sentiment percentages and DataFrame with sentiment labels.
    """
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    
    temp = df[df['user'] != 'group_notification'].copy()
    temp = temp[temp['message'] != '<Media omitted>\n'].copy()
    
    if temp.empty or len(temp) == 0:
        return {
            'Positive': 0.0,
            'Negative': 0.0,
            'Neutral': 0.0,
            'df': pd.DataFrame()
        }
    
    # Analyze sentiment for each message
    temp[['sentiment_label', 'confidence']] = temp['message'].apply(
        lambda x: pd.Series(analyze_hinglish_sentiment(x))
    )
    
    # Calculate percentages
    sentiment_counts = temp['sentiment_label'].value_counts()
    total = len(temp)
    
    sentiment_dist = {
        'Positive': (sentiment_counts.get('Positive', 0) / total) * 100,
        'Negative': (sentiment_counts.get('Negative', 0) / total) * 100,
        'Neutral': (sentiment_counts.get('Neutral', 0) / total) * 100,
        'df': temp[['user', 'message', 'sentiment_label', 'confidence']].head(20)
    }
    
    return sentiment_dist


def get_emotion_distribution(selected_user, df):
    """
    Calculate emotion distribution across messages.
    Returns a DataFrame with emotion counts and percentages.
    """
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    
    temp = df[df['user'] != 'group_notification'].copy()
    temp = temp[temp['message'] != '<Media omitted>\n'].copy()
    
    if temp.empty or len(temp) == 0:
        return pd.DataFrame()
    
    # Analyze emotion for each message
    temp['emotion'] = temp['message'].apply(analyze_emotion)
    
    # Get emotion distribution
    emotion_counts = temp['emotion'].value_counts().reset_index()
    emotion_counts.columns = ['Emotion', 'Count']
    emotion_counts['Percentage'] = (emotion_counts['Count'] / len(temp)) * 100
    
    return emotion_counts


def sentiment_over_time_hinglish(selected_user, df):
    """
    Analyze sentiment trend over time using Hinglish sentiment analysis.
    Returns DataFrame with dates and average sentiment scores.
    """
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    
    temp = df[df['user'] != 'group_notification'].copy()
    temp = temp[temp['message'] != '<Media omitted>\n'].copy()
    
    if temp.empty or len(temp) == 0:
        return pd.DataFrame()
    
    # Analyze sentiment for each message
    temp[['sentiment_label', 'confidence']] = temp['message'].apply(
        lambda x: pd.Series(analyze_hinglish_sentiment(x))
    )
    
    # Convert sentiment label to numeric score
    sentiment_score_map = {'Positive': 1, 'Neutral': 0, 'Negative': -1}
    temp['sentiment_score'] = temp['sentiment_label'].map(sentiment_score_map)
    
    # Ensure only_date column
    if 'only_date' not in temp.columns and 'date' in temp.columns:
        temp['only_date'] = pd.to_datetime(temp['date']).dt.date
    
    # Group by date and calculate average sentiment
    sentiment_timeline = temp.groupby('only_date').agg({
        'sentiment_score': 'mean',
        'sentiment_label': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Neutral'
    }).reset_index()
    
    sentiment_timeline.columns = ['only_date', 'sentiment_score', 'dominant_sentiment']
    
    return sentiment_timeline















