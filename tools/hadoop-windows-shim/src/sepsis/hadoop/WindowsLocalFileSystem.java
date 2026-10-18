package sepsis.hadoop;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.LocalFileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.fs.RawLocalFileSystem;
import org.apache.hadoop.fs.permission.FsPermission;

/**
 * Local filesystem for running Spark natively on Windows without winutils.exe.
 *
 * <p>Hadoop's {@link RawLocalFileSystem} applies POSIX permissions after every
 * mkdir and file create. Without the native Windows library it shells out to
 * {@code winutils.exe chmod}, which Apache does not ship, so every Parquet
 * write fails. NTFS has no POSIX mode bits for that call to set in the first
 * place, so skipping it changes nothing about the files that are written.
 *
 * <p>Directory listing has the same problem from a different angle:
 * {@code FileUtil.list} first checks readability through
 * {@code NativeIO.Windows.access}, which is called without checking that the
 * native library loaded, and so dies with {@link UnsatisfiedLinkError}. The
 * listing is rebuilt here from {@link File#list()}.
 *
 * <p>Development use on Windows only. The Docker/HDFS deployment never loads
 * this class.
 */
public class WindowsLocalFileSystem extends LocalFileSystem {

    public WindowsLocalFileSystem() {
        super(new NoPermissionRawLocalFileSystem());
    }

    /** Raw local filesystem whose permission and ownership updates are no-ops. */
    public static class NoPermissionRawLocalFileSystem extends RawLocalFileSystem {
        @Override
        public void setPermission(Path path, FsPermission permission) throws IOException {
            // NTFS has no POSIX mode bits; see the class comment.
        }

        @Override
        public void setOwner(Path path, String username, String groupname) throws IOException {
            // Same reason as setPermission.
        }

        @Override
        public FileStatus[] listStatus(Path path) throws IOException {
            File local = pathToFile(path);
            if (!local.exists()) {
                throw new FileNotFoundException("File " + path + " does not exist");
            }
            if (!local.isDirectory()) {
                return new FileStatus[] {getFileStatus(path)};
            }
            String[] names = local.list();
            if (names == null) {
                throw new IOException("Cannot list directory " + path);
            }
            List<FileStatus> statuses = new ArrayList<>(names.length);
            for (String name : names) {
                try {
                    statuses.add(getFileStatus(new Path(path, new Path(null, null, name))));
                } catch (FileNotFoundException removedSinceListing) {
                    // Deleted between list() and stat; RawLocalFileSystem skips these too.
                }
            }
            return statuses.toArray(new FileStatus[0]);
        }
    }
}
