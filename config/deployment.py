import os


COMMUNITY_CLOUD = (
    os.environ.get("CLIMATE_DEPLOYMENT_TARGET") == "streamlit_community_cloud"
)
