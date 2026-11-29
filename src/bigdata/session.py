"""SparkSession factory shared by the batch jobs, the streaming job and the tests.

Two runtime modes, selected by ``SPARK_MASTER``:

* ``local[*]`` (default) - one JVM on this machine. On Windows this needs the
  filesystem shim in ``tools/hadoop-windows-shim``, which is built on demand.
* ``spark://host:7077`` - a standalone cluster, as started by
  ``docker/compose.yaml``. The driver must then run inside the cluster network
  with the same Python minor version as the workers, so the Windows shim is
  never involved.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from src.shared.paths import PROJECT_ROOT

SHIM_DIR = PROJECT_ROOT / "tools" / "hadoop-windows-shim"
SHIM_JAR = SHIM_DIR / "build" / "sepsis-windows-localfs.jar"
SHIM_CLASS = "sepsis.hadoop.WindowsLocalFileSystem"
LOCAL_SCRATCH = PROJECT_ROOT / ".spark_tmp"


def is_windows() -> bool:
    return os.name == "nt"


def _java_tool(name: str) -> str:
    suffix = ".exe" if is_windows() else ""
    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        candidate = Path(java_home) / "bin" / f"{name}{suffix}"
        if candidate.is_file():
            return str(candidate)
    found = shutil.which(name)
    if not found:
        raise RuntimeError(
            f"'{name}' not found. A JDK (not only a JRE) is required to build the "
            "Windows filesystem shim; set JAVA_HOME to a JDK 17+."
        )
    return found


def ensure_windows_shim() -> Path:
    """Build the Windows local-filesystem shim jar if it is missing or stale."""
    sources = sorted(str(path) for path in (SHIM_DIR / "src").rglob("*.java"))
    if SHIM_JAR.is_file() and all(
        Path(source).stat().st_mtime <= SHIM_JAR.stat().st_mtime for source in sources
    ):
        return SHIM_JAR

    import pyspark

    jars = Path(pyspark.__file__).parent / "jars"
    hadoop_api = next(jars.glob("hadoop-client-api-*.jar"), None)
    if hadoop_api is None:
        raise RuntimeError(f"hadoop-client-api jar not found under {jars}")
    classes = SHIM_DIR / "build" / "classes"
    classes.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [_java_tool("javac"), "-nowarn", "-cp", str(hadoop_api), "-d", str(classes), *sources],
        check=True,
    )
    subprocess.run([_java_tool("jar"), "cf", str(SHIM_JAR), "-C", str(classes), "."], check=True)
    return SHIM_JAR


#: Jars a package needs on a local Windows driver (artifact-name prefixes).
_PACKAGE_JARS = {
    "spark-sql-kafka-0-10": ["org.apache.spark_spark-sql-kafka-0-10", "org.apache.spark_spark-token-provider-kafka-0-10",
                             "org.apache.kafka_kafka-clients", "org.apache.commons_commons-pool2"],
}


def _resolved_package_jars(packages: str) -> list[str]:
    """Locate already-resolved Ivy jars for ``packages`` (resolve once with any Spark run)."""
    caches = sorted(Path.home().glob(".ivy2*/jars"), reverse=True)
    found = []
    for package in packages.split(","):
        prefixes = next((v for k, v in _PACKAGE_JARS.items() if k in package), None)
        if prefixes is None:
            raise RuntimeError(f"No local-Windows jar mapping for package {package}")
        for prefix in prefixes:
            match = next((j for cache in caches for j in sorted(cache.glob(f"{prefix}*.jar"))), None)
            if match is None:
                raise RuntimeError(f"{prefix}*.jar not in the Ivy cache; resolve {package} once on a Linux/Docker run "
                                   "or with `spark-submit --packages` first")
            found.append(match.as_posix())
    return found


def get_spark(
    app_name: str = "sepsis-bigdata",
    *,
    master: str | None = None,
    driver_memory: str | None = None,
    shuffle_partitions: int | None = None,
    ui: bool = True,
    extra_conf: dict[str, str] | None = None,
):
    """Return a configured SparkSession (creating it if none is active)."""
    from pyspark.sql import SparkSession

    master = master or os.environ.get("SPARK_MASTER", "local[*]")
    local = master.startswith("local")
    conf: dict[str, str] = {
        "spark.sql.session.timeZone": "UTC",
        "spark.sql.execution.arrow.pyspark.enabled": "true",
        "spark.sql.shuffle.partitions": str(
            shuffle_partitions or os.environ.get("SPARK_SHUFFLE_PARTITIONS", 16 if local else 48)
        ),
        "spark.ui.enabled": "true" if ui else "false",
        "spark.ui.showConsoleProgress": "false",
    }

    if local:
        # Workers are this interpreter; the default 'python3' does not exist on Windows.
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
        # Python workers unpickle functions defined in src.*, so they must be able
        # to import the project; the env is inherited when the JVM is launched.
        paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        if str(PROJECT_ROOT) not in paths:
            os.environ["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), *paths])
        LOCAL_SCRATCH.mkdir(parents=True, exist_ok=True)
        conf["spark.local.dir"] = LOCAL_SCRATCH.as_posix()
        conf["spark.driver.memory"] = driver_memory or os.environ.get("SPARK_DRIVER_MEMORY", "4g")
        if is_windows():
            jars = [ensure_windows_shim().as_posix()]
            # spark.jars.packages makes SparkContext.addJar copy jars through
            # Hadoop's FileUtil, which needs winutils.exe. In local mode the
            # executors ARE the driver JVM, so the resolved jars only need to be
            # on the driver class path.
            packages = (extra_conf or {}).get("spark.jars.packages")
            if packages:
                jars += _resolved_package_jars(packages)
                extra_conf = {k: v for k, v in extra_conf.items() if k != "spark.jars.packages"}
            # Must reach the JVM command line: a classpath set through
            # SparkSession.config() arrives after the JVM has already started.
            if "--driver-class-path" not in os.environ.get("PYSPARK_SUBMIT_ARGS", ""):
                os.environ["PYSPARK_SUBMIT_ARGS"] = f'--driver-class-path "{";".join(jars)}" pyspark-shell'
            conf["spark.hadoop.fs.file.impl"] = SHIM_CLASS
            conf["spark.hadoop.fs.file.impl.disable.cache"] = "true"
    else:
        # Advertise this container's own IP: several `compose run` containers of
        # one service share its DNS alias, so a hostname could route executors
        # to the wrong container.
        import socket

        conf["spark.driver.host"] = socket.gethostbyname(socket.gethostname())
        memory = driver_memory or os.environ.get("SPARK_DRIVER_MEMORY")
        if memory:
            conf["spark.driver.memory"] = memory
        executor_memory = os.environ.get("SPARK_EXECUTOR_MEMORY")
        if executor_memory:
            conf["spark.executor.memory"] = executor_memory
        # Resource-scaling experiments: cap total cores / cores per executor.
        for env, key in (("SPARK_CORES_MAX", "spark.cores.max"), ("SPARK_EXECUTOR_CORES", "spark.executor.cores")):
            if os.environ.get(env):
                conf[key] = os.environ[env]
        # Replication is decided by the writing client, and Spark's Hadoop client
        # never sees the cluster's hdfs-site.xml (it would default to 3).
        replication = os.environ.get("HDFS_REPLICATION")
        if replication:
            conf["spark.hadoop.dfs.replication"] = replication

    conf.update(extra_conf or {})
    builder = SparkSession.builder.master(master).appName(app_name)
    for key, value in conf.items():
        builder = builder.config(key, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel(os.environ.get("SPARK_LOG_LEVEL", "WARN"))
    return spark
