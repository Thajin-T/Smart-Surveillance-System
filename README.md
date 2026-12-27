### &#x20;                            ***Smart Surveillance System***



An AI-powered Smart Surveillance System developed using Python, YOLOv8, OpenCV, PostgreSQL, Streamlit, and Machine Learning.



###### **Project Overview**



The Smart Surveillance System automates video surveillance by detecting and tracking people, monitoring predefined zones, and recording incidents for further review.



The system uses computer vision and object detection to identify people and monitor their activities. Detected incidents are stored in a PostgreSQL database, while an interactive Streamlit application helps users review and manage incident records.



###### **Key Features**



* &#x20;Person Detection: Uses YOLOv8m for real-time person detection.
* &#x20;Person Tracking: Tracks detected people across video frames.
* &#x20;Multi-Zone Monitoring: Monitors predefined surveillance zones.
* &#x20;Intrusion Detection: Identifies unauthorized entry into restricted zones.
* &#x20;Loitering Detection: Identifies people remaining in monitored areas beyond a configured duration.
* &#x20;Video Evidence: Records video evidence associated with detected incidents.
* &#x20;Incident Management: Stores and manages incident information using PostgreSQL.
* &#x20;NLP-Based Incident Reporting: Generates readable text descriptions of detected incidents.
* &#x20;Interactive Dashboard: Uses Streamlit to display and manage incident records.
* &#x20;Machine Learning Enhancement: Includes an experimental Random Forest model for incident classification.



###### **Technologies Used**



&#x20;Programming Language : Python

&#x20;Object Detection : YOLOv8m

&#x20;Computer Vision : OpenCV

&#x20;Machine Learning : Scikit-learn, Random Forest

&#x20;Deep Learning Framework : PyTorch

&#x20;Database : PostgreSQL

&#x20;Dashboard : Streamlit, Power BI

&#x20;Data Processing : Pandas, NumPy



###### **Project Structure**



Smart-Surveillance-System/

│

├── incident\_manager\_nlp.py

├── multiple\_zone\_monitoring\_video\_evidence.py

├── train\_random\_forest.py

├── .gitignore

└── README.md



Note: Private recordings, datasets, model weights, trained model files, and local environment folders are excluded from the public repository.



###### **How the System Works**



1\. OpenCV captures video from the camera.

2\. YOLOv8m detects people in the video frames.

3\. Person tracking maintains identities across frames.

4\. The system monitors predefined surveillance zones.

5\. Detected incidents are recorded in PostgreSQL.

6\. Video evidence is generated for relevant incidents.

7\. The Streamlit application displays incident records and generates readable incident reports.

8\. Power BI provides visual analysis of surveillance incidents.



###### **Machine Learning Enhancement**



An experimental Random Forest classifier is included to explore incident classification using features such as:



* &#x20;Duration of activity
* &#x20;Detection count
* &#x20;Average detection confidence
* &#x20;Bounding box dimensions
* &#x20;Hour of the day



The model is intended for learning and experimentation rather than reliable security decision-making.



###### **Applications**



* &#x20;Restricted-area monitoring
* &#x20;Workplace surveillance
* &#x20;Campus security
* &#x20;Automated incident documentation
* &#x20;Surveillance data analysis



###### **Future Improvements**



* &#x20;Expand testing with more diverse surveillance scenarios.
* &#x20;Improve incident classification using larger and more representative datasets.
* &#x20;Optimize detection performance.
* &#x20;Enhance dashboard analytics and reporting.



###### **Author**



Thajin T



B.Sc. Computer Science Graduate | Aspiring Data Scientist



GitHub: https://github.com/Thajin-T



This project was developed as part of practical learning and skill development in Data Science, Computer Vision, and Machine Learning.


## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Thajin-T/Smart-Surveillance-System.git
cd Smart-Surveillance-System
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment (Windows)

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure PostgreSQL

Install PostgreSQL and make sure its service is running.

Create the database:

```sql
CREATE DATABASE smart_surveillance;
```

Execute the database schema:

```bash
psql -U postgres -d smart_surveillance -f database/schema.sql
```

The schema creates the following four tables:

- incidents
- detections
- incident_reports
- model_predictions

### 6. Database Connection

| Setting | Value |
|---|---|
| Host | localhost |
| Port | 5432 |
| Database | smart_surveillance |
| Username | postgres |
| Password | Your PostgreSQL password |

Use your own PostgreSQL password. Never publish database credentials.

## Running the Application

### 1. Start the Surveillance System

```bash
python multiple_zone_monitoring_video_evidence.py
```

### 2. Start the Incident Management Dashboard

Open another terminal in the project folder and run:

```bash
streamlit run incident_manager_nlp.py
```

## Important Notes

- The project uses a pretrained YOLOv8m model for person detection.
- The Random Forest component is an experimental machine learning enhancement.
- The model predictions should not be treated as reliable security decisions.
- Camera access and a configured PostgreSQL database are required.

