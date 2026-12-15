import uvicorn

from . import config

uvicorn.run("h3_image_studio.server:app", host=config.HOST, port=config.PORT)
