"""
AWS Lambda handler for DocuShield AI Forensics Platform
"""
from mangum import Mangum
from api.main import app

# Create Lambda handler using Mangum
handler = Mangum(app, lifespan="off")


def lambda_handler(event, context):
    """
    AWS Lambda entry point

    Args:
        event: Lambda event (API Gateway proxy event)
        context: Lambda context

    Returns:
        API Gateway proxy response
    """
    return handler(event, context)
