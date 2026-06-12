import re
import pandas as pd
from datetime import datetime


def detect_date_order(raw_dates):
    month_first_votes = 0
    day_first_votes = 0

    for raw_date in raw_dates:
        match = re.match(r'(\d{1,2})/(\d{1,2})/', raw_date)
        if not match:
            continue

        first, second = map(int, match.groups())
        if first > 12:
            day_first_votes += 1
        elif second > 12:
            month_first_votes += 1

    return 'month_first' if month_first_votes > day_first_votes else 'day_first'


def parse_message_date(raw_date, date_order):
    normalized_date = raw_date.replace('\u202f', ' ').replace('\xa0', ' ')
    day_first_formats = (
        '%d/%m/%Y, %H:%M - ',
        '%d/%m/%y, %H:%M - ',
        '%d/%m/%Y, %I:%M %p - ',
        '%d/%m/%y, %I:%M %p - ',
    )
    month_first_formats = (
        '%m/%d/%Y, %H:%M - ',
        '%m/%d/%y, %H:%M - ',
        '%m/%d/%Y, %I:%M %p - ',
        '%m/%d/%y, %I:%M %p - ',
    )
    date_formats = (
        month_first_formats + day_first_formats
        if date_order == 'month_first'
        else day_first_formats + month_first_formats
    )

    for date_format in date_formats:
        try:
            return datetime.strptime(normalized_date, date_format)
        except ValueError:
            continue

    raise ValueError(f"Unsupported WhatsApp date format: {raw_date!r}")

def preprocess(data):
    pattern = r'\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}(?:[\s\u202f\xa0]?(?:AM|PM|am|pm))?\s-\s'

    messages = re.split(pattern, data)[1:]
    dates = re.findall(pattern, data)

    if not dates:
        raise ValueError("No WhatsApp messages were found. Please upload the exported .txt chat file.")

    date_order = detect_date_order(dates)
    df = pd.DataFrame({'user_message': messages, 'message_date': dates})
    # convert message_date type
    df['message_date'] = df['message_date'].apply(lambda raw_date: parse_message_date(raw_date, date_order))

    df.rename(columns={'message_date': 'date'}, inplace=True)

    users = []
    messages = []
    for message in df['user_message']:
        entry = re.split(r'([\w\W]+?):\s', message)
        if entry[1:]:  # user name
            users.append(entry[1])
            messages.append(" ".join(entry[2:]))
        else:
            users.append('group_notification')
            messages.append(entry[0])

    df['user'] = users
    df['message'] = messages
    df.drop(columns=['user_message'], inplace=True)

    df['only_date'] = df['date'].dt.date
    df['year'] = df['date'].dt.year
    df['month_num'] = df['date'].dt.month
    df['month'] = df['date'].dt.month_name()
    df['day'] = df['date'].dt.day
    df['day_name'] = df['date'].dt.day_name()
    df['hour'] = df['date'].dt.hour
    df['minute'] = df['date'].dt.minute

    period = []
    for hour in df[['day_name', 'hour']]['hour']:
        if hour == 23:
            period.append(str(hour) + "-" + str('00'))
        elif hour == 0:
            period.append(str('00') + "-" + str(hour + 1))
        else:
            period.append(str(hour) + "-" + str(hour + 1))

    df['period'] = period

    return df
