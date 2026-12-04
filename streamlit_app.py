import os

os.environ["CLIMATE_DEPLOYMENT_TARGET"] = "streamlit_community_cloud"

from dashboard.app import main


main()
