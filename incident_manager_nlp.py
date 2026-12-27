import streamlit as st
import psycopg2
import pandas as pd
import os
import shutil
import subprocess
import joblib

st.set_page_config(
    page_title="Smart Surveillance - Incident Manager",
    page_icon="ðŸ“¹",
    layout="wide"
)
st.markdown("""
<style>
.stApp {
    background-color: #0B1220;
    color: #FFFFFF;
}

h1, h2, h3, p, label {
    color: #FFFFFF;
}

[data-testid="stMetric"] {
    background-color: #17263F;
    border: 1px solid #263D5C;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #A9BCD5;
}

[data-testid="stMetricValue"] {
    color: #35D5FF;
}

[data-testid="stDataFrame"] {
    border: 1px solid #263D5C;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="padding: 10px 0 20px 0;">
    <h1 style="color:#35D5FF; margin-bottom:0;">
        ðŸ›¡ï¸ SMART SURVEILLANCE SYSTEM
    </h1>
    <p style="color:#A9BCD5; font-size:17px;">
        Intelligent Monitoring | Incident Management | Evidence Tracking
    </p>
    <hr style="border:1px solid #263D5C;">
</div>
""", unsafe_allow_html=True)
if "incidents_df" not in st.session_state:
    st.session_state.incidents_df = None

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "db_password" not in st.session_state:
    st.session_state.db_password = None
DB_HOST = "localhost"
DB_PORT = "5432"
DB_NAME = "smart_surveillance"
DB_USER = "postgres"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
def load_incidents(password):
    connection = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        database=DB_NAME,
        user=DB_USER,
        password=password
    )
    query = """
        SELECT
            i.incident_id,
            i.camera_name,
            i.event_type,
            i.event_time,
            i.status,
            i.confidence,
            EXTRACT(HOUR FROM i.event_time) AS hour_of_day,
            EXTRACT(EPOCH FROM (i.end_time - i.event_time))
                AS duration_seconds,
            COUNT(d.detection_id)::int AS detection_count,
            AVG(d.confidence) AS avg_confidence,
            AVG(d.x2 - d.x1) AS avg_box_width,
            AVG(d.y2 - d.y1) AS avg_box_height
        FROM public.incidents AS i
        LEFT JOIN public.detections AS d
            ON i.incident_id = d.incident_id
        GROUP BY
            i.incident_id,
            i.camera_name,
            i.event_type,
            i.event_time,
            i.end_time,
            i.status,
            i.confidence
        ORDER BY i.event_time DESC;
    """
    try:
        df = pd.read_sql_query(query, connection)
    finally:
        connection.close()

    return df
ML_MODEL_PATH = os.path.join(
    BASE_DIR,
    "random_forest_surveillance.pkl"
)
ML_FEATURE_COLUMNS = [
    "hour_of_day",
    "duration_seconds",
    "detection_count",
    "avg_confidence",
    "avg_box_width",
    "avg_box_height"
]
@st.cache_resource
def load_random_forest_model(model_path):
    """Load the trained Random Forest pipeline once per app session."""
    if not os.path.isfile(model_path):
        return None
    return joblib.load(model_path)
def resolve_evidence_path(path):
    if not path:
        return None
    path = os.path.expanduser(str(path).strip())
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(
        os.path.join(BASE_DIR, path)
    )
def convert_video_for_browser(video_path):
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise FileNotFoundError(
            "FFmpeg was not found. Check your Windows PATH."
        )
    converted_path = (
        os.path.splitext(video_path)[0] + "_streamlit.mp4"
    )
    if (
        os.path.isfile(converted_path)
        and os.path.getmtime(converted_path)
        >= os.path.getmtime(video_path)
    ):
        return converted_path
    command = [
        ffmpeg_path,
        "-y",
        "-i", video_path,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-movflags", "+faststart",
        converted_path
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )
    if result.returncode != 0:
        error_message = result.stderr[-2000:]
        raise RuntimeError(
            f"FFmpeg conversion failed:\n{error_message}"
        )
    if not os.path.isfile(converted_path):
        raise RuntimeError(
            "Converted video file was not created."
        )
    return converted_path
if not st.session_state.logged_in:
    password = st.text_input(
        "PostgreSQL Password",
        type="password"
    )
    if st.button("Connect to Database"):
        try:
            df = load_incidents(password)
            st.session_state.incidents_df = df
            st.session_state.db_password = password
            st.session_state.logged_in = True
            st.rerun()
        except Exception as e:
            st.error(
                f"Database connection failed: {e}"
            )
if st.session_state.logged_in:
    st.success(
        "Connected to PostgreSQL successfully!"
    )
    if st.button("ðŸ”„ Refresh Incident Data"):
        st.session_state.incidents_df = load_incidents(
            st.session_state.db_password
        )
        st.success("Incident data refreshed successfully!")
        st.rerun()
    df = st.session_state.incidents_df
    total_incidents = len(df)
    intrusion_count = len(
        df[df["event_type"].str.lower() == "intrusion"]
    )
    loitering_count = len(
        df[df["event_type"].str.lower() == "loitering"]
    )
    pending_count = len(
        df[df["status"].str.lower() == "pending"]
    )
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            "Total Incidents",
            total_incidents
        )
    with col2:
        st.metric(
            "Intrusion Incidents",
            intrusion_count
        )
    with col3:
        st.metric(
            "Loitering Incidents",
             loitering_count
        )
    with col4:
        st.metric(
            "Pending Incidents",
            pending_count
        )
    st.subheader("Filter Incidents")
    search_id = st.text_input(
        "Search by Incident ID",
        placeholder="Enter an incident ID..."
    )
    col1, col2 = st.columns(2)
    with col1:
        event_options = (
            ["All"] +
            sorted(
                df["event_type"]
                .dropna()
                .unique()
                .tolist()
            )
        )
        event_filter = st.selectbox(
            "Event Type",
            event_options
        )
    with col2:
        status_filter = st.selectbox(
            "Incident Status",
            [
                "All",
                "pending",
                "reviewed",
                "dismissed"
            ]
        )
    filtered_df = df.copy()
    if search_id.strip():
        if search_id.strip().isdigit():
            filtered_df = filtered_df[
                filtered_df["incident_id"] ==
                int(search_id.strip())
            ]
        else:
            filtered_df = filtered_df.iloc[0:0]
    if event_filter != "All":
        filtered_df = filtered_df[
            filtered_df["event_type"] == event_filter
        ]
    if status_filter != "All":

        filtered_df = filtered_df[
            filtered_df["status"] == status_filter
        ]

    st.subheader("Incident Records")
    display_df = filtered_df[
        [
            "incident_id",
            "camera_name",
            "event_type",
            "event_time",
            "status",
            "confidence"
        ]
    ].copy()
    display_df = display_df.rename(columns={
        "incident_id": "Incident ID",
        "camera_name": "Camera",
        "event_type": "Event Type",
        "event_time": "Event Time",
        "status": "Status",
        "confidence": "Confidence"
    })
    display_df["Confidence"] = (
        display_df["Confidence"].apply(
        lambda x: f"{x:.2%}" if pd.notna(x) else "N/A"
        )
    )
    st.dataframe(
        display_df.style.map(
            lambda value: (
                "color: #FFB84D; font-weight: bold"
                if value == "pending"
                else
                "color: #35D5FF; font-weight: bold"
                if value == "reviewed"
                else
                "color: #FF6B6B; font-weight: bold"
                if value == "dismissed"
                else ""
            ),
            subset=["Status"]
        ),
        use_container_width=True,
        hide_index=True
    )
    st.write(
        f"Showing {len(filtered_df)} of {len(df)} incidents"
    )
    st.divider()
    st.subheader("Incident Analytics")
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.write("### Incidents by Event Type")
        event_counts = df["event_type"].value_counts()
        st.bar_chart(event_counts)
    with chart_col2:
        st.write("### Incidents by Status")
        status_counts = df["status"].value_counts()
        st.bar_chart(status_counts)

    st.divider()
    st.subheader("Incident Evidence")
    if not df.empty:
        evidence_incident_id = st.selectbox(
            "Select Incident to View Evidence",
            df["incident_id"].tolist(),
            key="evidence_incident"
        )
        selected_record = df[
            df["incident_id"] == evidence_incident_id
        ].iloc[0]
        st.write("### Incident Details")
        col1, col2, col3 = st.columns(3)
        col1.metric(
            "Incident ID",
            evidence_incident_id
        )
        col2.metric(
            "Event Type",
            selected_record["event_type"]
        )
        col3.metric(
            "Status",
            str(selected_record["status"]).capitalize()
        )
        st.write(
            "Camera:",
            selected_record["camera_name"]
        )
        st.write(
            "Event Time:",
            str(selected_record["event_time"])
        )
        if pd.notna(selected_record["confidence"]):

            st.write(
                "Confidence:",
                f"{selected_record['confidence']:.2%}"
            )
        else:

            st.write("Confidence: Not available")
        st.divider()
        st.write("### NLP Incident Report")
        event_type = str(selected_record["event_type"]).strip()
        event_lower = event_type.lower()
        if event_lower == "intrusion":
            zone_name = "restricted zone"
        elif event_lower == "monitoring":
            zone_name = "monitoring zone"
        elif event_lower == "loitering":
            zone_name = "loitering zone"
        else:
            zone_name = None
        event_time = pd.to_datetime(
            selected_record["event_time"], errors="coerce"
        )
        confidence = pd.to_numeric(
            selected_record["confidence"], errors="coerce"
        )
        duration = pd.to_numeric(
            selected_record["duration_seconds"], errors="coerce"
        )
        if pd.notna(event_time):
            time_text = event_time.strftime("%I:%M %p").lstrip("0")
        else:
            time_text = None
        report_parts = []
        article = "an" if event_lower.startswith(("intrusion",)) else "a"
        if zone_name and time_text:
            report_parts.append(
                f"{article.capitalize()} {event_lower} incident was detected in the "
                f"{zone_name} at {time_text}."
            )
        elif zone_name:
            report_parts.append(
                f"{article.capitalize()} {event_lower} incident was detected in the {zone_name}."
            )
        elif time_text:
            report_parts.append(
                f"{article.capitalize()} {event_lower} event was detected at {time_text}."
            )
        else:
            report_parts.append(
                f"{article.capitalize()} {event_lower} event was detected."
            )
        if pd.notna(duration) and duration >= 0:
            duration_text = (
                f"{int(duration)} seconds"
                if float(duration).is_integer()
                else f"{duration:.1f} seconds"
            )
            report_parts.append(
                f"The person remained in the zone for {duration_text}."
            )
        if pd.notna(confidence):
            report_parts.append(
                f"The detection confidence was {confidence:.0%}."
            )
        st.info(" ".join(report_parts))

        st.divider()
        st.write("### Machine Learning Prediction")
        try:
            ml_model = load_random_forest_model(ML_MODEL_PATH)
            if ml_model is None:
                st.info(
                    "Trained model not found. Make sure "
                    "'random_forest_surveillance.pkl' is in the "
                    "Smart Surveillance project folder."
                )
            else:
                ml_input = selected_record[
                    ML_FEATURE_COLUMNS
                ].to_frame().T
                for feature in ML_FEATURE_COLUMNS:
                    ml_input[feature] = pd.to_numeric(
                        ml_input[feature],
                        errors="coerce"
                    )
                predicted_label = ml_model.predict(ml_input)[0]
                predicted_probabilities = ml_model.predict_proba(
                    ml_input
                )[0]
                class_probabilities = dict(
                    zip(ml_model.classes_, predicted_probabilities)
                )
                st.metric(
                    "Predicted Label",
                    str(predicted_label)
                )
                probability_col1, probability_col2 = st.columns(2)
                with probability_col1:
                    st.metric(
                        "Normal probability",
                        f"{class_probabilities.get('Normal', 0):.2%}"
                    )
                with probability_col2:
                    st.metric(
                        "Suspicious probability",
                        f"{class_probabilities.get('Suspicious', 0):.2%}"
                    )
        except Exception as e:
            st.error(
                f"Unable to generate the ML prediction: {e}"
            )
        connection = psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            database=DB_NAME,
            user=DB_USER,
            password=st.session_state.db_password
        )
        try:
            cursor = connection.cursor()
            cursor.execute(
                """
                SELECT snapshot_path, clip_path
                FROM public.incidents
                WHERE incident_id = %s;
                """,
                (int(evidence_incident_id),)
            )
            evidence = cursor.fetchone()
        finally:
            connection.close()
        if evidence:
            snapshot_path, clip_path = evidence
            col1, col2 = st.columns(2)
            with col1:
                st.write("### Snapshot")
                resolved_snapshot = resolve_evidence_path(
                    snapshot_path
                )
                if resolved_snapshot:
                    if os.path.isfile(resolved_snapshot):
                        st.image(
                            resolved_snapshot,
                            caption="Incident Snapshot",
                            use_container_width=True
                        )
                    else:
                        st.warning(
                            f"Snapshot file not found: {resolved_snapshot}"
                        )
                else:
                    st.info(
                        "No snapshot available."
                    )
            with col2:
                st.write("### Video Recording")
                resolved_clip = resolve_evidence_path(
                    clip_path
                )
                if resolved_clip:
                    if os.path.isfile(resolved_clip):
                        try:
                            with st.spinner(
                                "Preparing video for playback..."
                            ):
                                converted_clip = (
                                    convert_video_for_browser(
                                        resolved_clip
                                    )
                                )
                            st.video(converted_clip)
                        except Exception as e:
                            st.error(
                                "Unable to prepare video."
                            )
                            st.code(str(e))
                    else:
                        st.warning(
                            f"Video file not found: {resolved_clip}"
                        )
                else:
                    st.info(
                        "No video recording available."
                    )
        else:
            st.warning(
                "No evidence records found."
            )
    else:
        st.info(
            "No incidents available."
        )

    st.divider()
    st.subheader("Update Incident Status")
    incident_ids = df["incident_id"].tolist()
    if incident_ids:
        selected_incident = st.selectbox(
            "Select Incident ID",
            incident_ids,
            key="selected_incident"
        )
        current_status = df.loc[
            df["incident_id"] == selected_incident,
            "status"
        ].iloc[0]
        st.write(
            f"Current Status: **{current_status}**"
        )
        new_status = st.selectbox(
            "Select New Status",
            [
                "pending",
                "reviewed",
                "dismissed"
            ],
            key="new_status"
        )
        if st.button("Update Status"):
            try:
                connection = psycopg2.connect(
                    host=DB_HOST,
                    port=DB_PORT,
                    database=DB_NAME,
                    user=DB_USER,
                    password=st.session_state.db_password
                )
                try:
                    cursor = connection.cursor()
                    cursor.execute(
                        """
                        UPDATE public.incidents
                        SET status = %s
                        WHERE incident_id = %s;
                        """,
                        (
                            new_status,
                            selected_incident
                        )
                    )
                    if cursor.rowcount == 0:

                        raise ValueError(
                            "Incident ID not found."
                        )
                    connection.commit()
                finally:
                    connection.close()
                st.success(
                    f"Incident {selected_incident} "
                    f"updated to {new_status}!"
                )
                st.session_state.incidents_df = (
                    load_incidents(
                        st.session_state.db_password
                    )
                )
                st.rerun()
            except Exception as e:
                st.error(
                    f"Status update failed: {e}"
                )
    else:
        st.info(
            "No incidents available."
        )
