from setuptools import setup
setup(name="raven_perception",version="0.1.0",packages=["raven_perception"],data_files=[("share/ament_index/resource_index/packages",["resource/raven_perception"]),("share/raven_perception",["package.xml"])],install_requires=["setuptools"],zip_safe=True,entry_points={"console_scripts":["raven_perception_node=raven_perception.node:main"]})
