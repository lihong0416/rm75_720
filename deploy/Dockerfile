FROM rm75-720/system:1
LABEL org.opencontainers.image.title="RM75 real arm on Genio 720"
COPY python/ /opt/rm75/python/
COPY hardware/ /opt/rm75/hardware/
COPY npu/ /opt/rm75/npu/
COPY assets/ /assets/
COPY app/ /app/
COPY web/ /web/
ENV HOME=/tmp ROS_HOME=/tmp/ros ROS_DOMAIN_ID=96 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2 PYTHONPATH=/app:/opt/rm75/python:/opt/rm75/hardware PYTHONDONTWRITEBYTECODE=1 LANG=C.UTF-8
