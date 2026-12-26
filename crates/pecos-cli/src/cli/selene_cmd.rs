//! Implementation of the `selene` subcommand

use pecos_build::Result;
use pecos_build::errors::Error;
use std::path::{Path, PathBuf};
use std::{fs, io};

/// Selene plugin definition
struct SelenePlugin {
    /// Rust crate name (e.g., "pecos-selene-statevec")
    crate_name: String,
    /// Library base name without extension (e.g., `pecos_selene_statevec`)
    lib_name: String,
    /// Python package directory relative to repo root
    python_pkg_path: String,
}

/// Discover Selene plugins by scanning python/selene-plugins/ for directories
/// matching the `pecos-selene-*` pattern. Each plugin follows the convention:
///   crate name:    pecos-selene-{name}
///   lib name:      `pecos_selene`_{name}
///   python path:   python/selene-plugins/pecos-selene-{name}/python/pecos_selene_{name}
fn discover_plugins(repo_root: &Path) -> Vec<SelenePlugin> {
    let plugins_dir = repo_root.join("python/selene-plugins");
    let mut plugins = Vec::new();

    let Ok(entries) = fs::read_dir(&plugins_dir) else {
        return plugins;
    };

    for entry in entries.flatten() {
        let dir_name = entry.file_name().to_string_lossy().to_string();
        if !dir_name.starts_with("pecos-selene-") || !entry.path().is_dir() {
            continue;
        }

        let lib_name = dir_name.replace('-', "_");
        let python_pkg_path = format!("python/selene-plugins/{dir_name}/python/{lib_name}");

        // Only include if the Python package directory exists
        if repo_root.join(&python_pkg_path).is_dir() {
            plugins.push(SelenePlugin {
                crate_name: dir_name,
                lib_name,
                python_pkg_path,
            });
        }
    }

    plugins.sort_by(|a, b| a.crate_name.cmp(&b.crate_name));
    plugins
}

/// Run the selene subcommand
pub fn run(command: super::SeleneCommands) -> Result<()> {
    match command {
        super::SeleneCommands::Install {
            plugin,
            profile,
            dry_run,
        } => run_install(plugin, &profile, dry_run),
        super::SeleneCommands::Clean {
            plugin,
            venv,
            dry_run,
            verbose,
        } => run_clean(plugin, venv, dry_run, verbose),
        super::SeleneCommands::List => run_list(),
    }
}

/// Get the repository root from the current directory
fn get_repo_root() -> Result<PathBuf> {
    // Try to find the repo root by looking for Cargo.toml with [workspace]
    let mut current = std::env::current_dir()?;

    loop {
        let cargo_toml = current.join("Cargo.toml");
        if cargo_toml.exists() {
            let content = fs::read_to_string(&cargo_toml)?;
            if content.contains("[workspace]") {
                return Ok(current);
            }
        }

        if !current.pop() {
            return Err(Error::Selene(
                "Could not find PECOS repository root (no workspace Cargo.toml found)".to_string(),
            ));
        }
    }
}

/// Get the library filename for the current platform
fn get_lib_filename(lib_name: &str) -> String {
    if cfg!(target_os = "windows") {
        format!("{lib_name}.dll")
    } else if cfg!(target_os = "macos") {
        format!("lib{lib_name}.dylib")
    } else {
        format!("lib{lib_name}.so")
    }
}

/// Get the target directory for a given profile
/// Note: Cargo's "dev" profile outputs to target/debug/, so we normalize "dev" to "debug"
fn get_target_dir(repo_root: &Path, profile: &str) -> PathBuf {
    let dir_name = if profile == "dev" { "debug" } else { profile };
    repo_root.join("target").join(dir_name)
}

/// Commands that rebuild a plugin library from scratch for `profile`.
///
/// Cargo keeps a second hard link to each library and restores the uplifted
/// copy from it, so deleting the uplifted file alone does not rebuild it.
/// `just build-selene` accepts only debug, dev, release and native; other
/// profiles are rebuilt and installed with cargo and the pecos CLI directly.
fn rebuild_hint(crate_name: &str, profile: &str) -> String {
    let profile_flag = match profile {
        "debug" | "dev" => String::new(),
        "release" => " --release".to_string(),
        other => format!(" --profile {other}"),
    };
    let rebuild = match profile {
        "debug" | "dev" | "release" | "native" => format!("`just build-selene {profile}`"),
        other => format!(
            "`cargo build --locked --profile {other} -p {crate_name}` and `pecos selene install --profile {other}`"
        ),
    };
    format!("run `cargo clean{profile_flag} -p {crate_name}`, then {rebuild}")
}

/// Prefix of the temporary files `install_library` renames into place.
const INSTALL_TEMP_PREFIX: &str = ".install-";

/// Install one library through a temporary file in the destination directory.
///
/// The final rename replaces whatever entry `dest` names (a file, a symlink, or
/// a hard link) without writing through it, and any failure keeps the
/// previously installed library. Temporary files left by an interrupted earlier
/// install are removed first, so they cannot be mistaken for a built library or
/// packaged into a wheel.
fn install_library(src: &Path, dest: &Path, rebuild: &str) -> io::Result<u64> {
    let with_context = |action: &str, path: &Path, error: io::Error| {
        io::Error::new(
            error.kind(),
            format!("cannot {action} {}: {error}", path.display()),
        )
    };
    let metadata = fs::metadata(src).map_err(|error| with_context("read", src, error))?;
    if !metadata.is_file() || metadata.len() == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{} is empty or not a regular library file; {rebuild}",
                src.display()
            ),
        ));
    }
    let dest_dir = dest.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} has no parent directory", dest.display()),
        )
    })?;
    for entry in fs::read_dir(dest_dir).map_err(|error| with_context("list", dest_dir, error))? {
        let path = entry
            .map_err(|error| with_context("list", dest_dir, error))?
            .path();
        let stale = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with(INSTALL_TEMP_PREFIX));
        if stale {
            fs::remove_file(&path)
                .map_err(|error| with_context("remove stale temporary file", &path, error))?;
        }
    }
    let temporary = tempfile::Builder::new()
        .prefix(INSTALL_TEMP_PREFIX)
        .tempfile_in(dest_dir)
        .map_err(|error| with_context("create a temporary file in", dest_dir, error))?;
    let bytes = fs::copy(src, temporary.path()).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "cannot copy {} to {}: {error}",
                src.display(),
                temporary.path().display()
            ),
        )
    })?;
    temporary.persist(dest).map_err(|error| {
        let remedy = if cfg!(windows) {
            "close processes that have the library loaded, and check that the destination is not a directory or read-only, then retry"
        } else {
            "check that the destination is not a directory and its parent is writable, then retry"
        };
        io::Error::new(
            error.error.kind(),
            format!(
                "cannot replace {}: {}; {remedy}",
                dest.display(),
                error.error
            ),
        )
    })?;
    Ok(bytes)
}

/// Install Selene plugins by copying compiled libraries to Python package directories
fn run_install(plugin: Option<String>, profile: &str, dry_run: bool) -> Result<()> {
    let repo_root = get_repo_root()?;
    let target_dir = get_target_dir(&repo_root, profile);
    let all_plugins = discover_plugins(&repo_root);

    // Filter plugins if a specific one was requested
    let plugins: Vec<&SelenePlugin> = match &plugin {
        Some(name) => all_plugins
            .iter()
            .filter(|p| p.crate_name == *name || p.lib_name == name.replace('-', "_"))
            .collect(),
        None => all_plugins.iter().collect(),
    };

    if plugins.is_empty()
        && let Some(name) = plugin
    {
        eprintln!("Unknown plugin: {name}");
        eprintln!("Available plugins:");
        for p in &all_plugins {
            eprintln!("  {}", p.crate_name);
        }
        return Err(Error::Selene(format!("Plugin '{name}' not found")));
    }

    let mut installed = 0;
    let mut skipped = 0;
    let mut failed = 0;

    for p in plugins {
        let lib_filename = get_lib_filename(&p.lib_name);
        let src = target_dir.join(&lib_filename);
        let dest_dir = repo_root.join(&p.python_pkg_path).join("_dist/lib");
        let dest = dest_dir.join(&lib_filename);

        if !src.exists() {
            println!(
                "Skipping {}: library not built ({})",
                p.crate_name,
                src.display()
            );
            skipped += 1;
            continue;
        }

        if dry_run {
            println!("Would copy: {} -> {}", src.display(), dest.display());
            installed += 1;
            continue;
        }

        // Create destination directory
        if let Err(e) = fs::create_dir_all(&dest_dir) {
            eprintln!("Failed to create directory {}: {e}", dest_dir.display());
            failed += 1;
            continue;
        }

        // Copy the main library
        match install_library(&src, &dest, &rebuild_hint(&p.crate_name, profile)) {
            Ok(bytes) => {
                println!(
                    "Installed {}: {} ({} bytes)",
                    p.crate_name,
                    dest.display(),
                    bytes
                );
                installed += 1;
            }
            Err(e) => {
                eprintln!(
                    "Failed to copy {} to {}: {e}",
                    src.display(),
                    dest.display()
                );
                failed += 1;
            }
        }
    }

    // Summary
    println!();
    if dry_run {
        println!("Dry run: {installed} would be installed, {skipped} skipped");
    } else {
        println!("Done: {installed} installed, {skipped} skipped, {failed} failed");
    }

    if failed > 0 {
        return Err(Error::Selene(format!(
            "{failed} plugin(s) failed to install"
        )));
    }

    Ok(())
}

/// Clean Selene plugin _dist directories and optionally venv installations
fn run_clean(plugin: Option<String>, venv: bool, dry_run: bool, verbose: u8) -> Result<()> {
    let repo_root = get_repo_root()?;
    let all_plugins = discover_plugins(&repo_root);

    // Filter plugins if a specific one was requested
    let plugins: Vec<&SelenePlugin> = match &plugin {
        Some(name) => all_plugins
            .iter()
            .filter(|p| p.crate_name == *name || p.lib_name == name.replace('-', "_"))
            .collect(),
        None => all_plugins.iter().collect(),
    };

    if plugins.is_empty()
        && let Some(name) = plugin
    {
        return Err(Error::Selene(format!("Plugin '{name}' not found")));
    }

    let mut cleaned = 0;
    let mut skipped = 0;

    // Clean _dist directories
    for p in &plugins {
        let dist_dir = repo_root.join(&p.python_pkg_path).join("_dist");

        if !dist_dir.exists() {
            skipped += 1;
            continue;
        }

        if dry_run {
            if verbose >= 1 {
                println!("Would remove: {}", dist_dir.display());
            }
            cleaned += 1;
            continue;
        }

        match fs::remove_dir_all(&dist_dir) {
            Ok(()) => {
                if verbose >= 1 {
                    println!("Removed: {}", dist_dir.display());
                }
                cleaned += 1;
            }
            Err(e) => {
                eprintln!("Failed to remove {}: {e}", dist_dir.display());
            }
        }
    }

    // Clean venv installations if requested
    if venv {
        cleaned += clean_venv_plugins(&repo_root, &plugins, dry_run, verbose);
    }

    // Summary (only if verbose or dry_run)
    if verbose >= 1 || dry_run {
        println!();
        if dry_run {
            println!("Dry run: {cleaned} would be cleaned, {skipped} already clean");
        } else {
            println!("Done: {cleaned} cleaned, {skipped} already clean");
        }
    }

    Ok(())
}

/// Clean selene plugins from .venv/lib/*/site-packages/
fn clean_venv_plugins(
    repo_root: &Path,
    plugins: &[&SelenePlugin],
    dry_run: bool,
    verbose: u8,
) -> usize {
    let venv_lib = repo_root.join(".venv/lib");
    if !venv_lib.exists() {
        return 0;
    }

    let mut cleaned = 0;

    // Find all python version directories
    if let Ok(entries) = fs::read_dir(&venv_lib) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name.starts_with("python") {
                    let site_packages = path.join("site-packages");
                    if site_packages.exists() {
                        cleaned += clean_site_packages(&site_packages, plugins, dry_run, verbose);
                    }
                }
            }
        }
    }

    cleaned
}

/// Clean selene plugins from a site-packages directory
fn clean_site_packages(
    site_packages: &Path,
    plugins: &[&SelenePlugin],
    dry_run: bool,
    verbose: u8,
) -> usize {
    let mut cleaned = 0;

    if let Ok(entries) = fs::read_dir(site_packages) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            let path = entry.path();

            // Check if this matches any plugin
            for p in plugins {
                // Match package directory or dist-info directory
                if name == p.lib_name
                    || (name.starts_with(&p.lib_name) && name.contains(".dist-info"))
                {
                    if dry_run {
                        if verbose >= 1 {
                            println!("Would remove: {}", path.display());
                        }
                        cleaned += 1;
                    } else if path.is_dir() {
                        if fs::remove_dir_all(&path).is_ok() {
                            if verbose >= 1 {
                                println!("Removed: {}", path.display());
                            }
                            cleaned += 1;
                        }
                    } else if fs::remove_file(&path).is_ok() {
                        if verbose >= 1 {
                            println!("Removed: {}", path.display());
                        }
                        cleaned += 1;
                    }
                    break;
                }
            }
        }
    }

    cleaned
}

/// List Selene plugins and their installation status
fn run_list() -> Result<()> {
    let repo_root = get_repo_root()?;
    let all_plugins = discover_plugins(&repo_root);

    println!("Selene Plugins:");
    println!();

    for p in &all_plugins {
        print!("  {}", p.crate_name);

        // Check if library is installed
        let dist_dir = repo_root.join(&p.python_pkg_path).join("_dist/lib");
        let lib_filename = get_lib_filename(&p.lib_name);
        let installed_lib = dist_dir.join(&lib_filename);

        if installed_lib.exists() {
            let size = installed_lib.metadata().map_or(0, |m| m.len());
            println!(" (installed, {size} bytes)");
        } else {
            println!(" (not installed)");
        }
    }

    // Check for available built libraries
    println!();
    println!("Built Libraries:");

    for profile in ["debug", "release", "native"] {
        let target_dir = get_target_dir(&repo_root, profile);
        let mut found = Vec::new();

        for p in &all_plugins {
            let lib_filename = get_lib_filename(&p.lib_name);
            let lib_path = target_dir.join(&lib_filename);
            if lib_path.exists() {
                found.push(p.crate_name.as_str());
            }
        }

        if !found.is_empty() {
            println!("  {profile}: {}", found.join(", "));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const REBUILD: &str = "run the rebuild";
    const LIBRARY: &[u8] = b"compiled library";

    fn library_paths() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let directory = tempfile::tempdir().expect("test directory");
        let src = directory.path().join("built");
        let dest = directory.path().join("installed");
        fs::write(&src, LIBRARY).expect("write source library");
        (directory, src, dest)
    }

    /// Entries other than `src` and `dest`, such as leftover temporary files.
    fn stray_entries(directory: &Path) -> Vec<PathBuf> {
        fs::read_dir(directory)
            .expect("list test directory")
            .map(|entry| entry.expect("directory entry").path())
            .filter(|path| !path.ends_with("built") && !path.ends_with("installed"))
            .collect()
    }

    #[cfg(unix)]
    #[test]
    fn replaces_symlink_without_truncating_source() {
        let (directory, src, dest) = library_paths();
        std::os::unix::fs::symlink(&src, &dest).expect("link to source");

        install_library(&src, &dest, REBUILD).expect("install over symlink");

        assert_eq!(fs::read(&src).expect("read source"), LIBRARY);
        assert!(
            fs::symlink_metadata(&dest)
                .expect("installed entry")
                .is_file()
        );
        assert_eq!(fs::read(dest).expect("read installed library"), LIBRARY);
        assert_eq!(stray_entries(directory.path()), Vec::<PathBuf>::new());
    }

    #[cfg(unix)]
    #[test]
    fn replaces_dangling_symlink() {
        let (directory, src, dest) = library_paths();
        let missing = directory.path().join("missing");
        std::os::unix::fs::symlink(&missing, &dest).expect("dangling link");

        install_library(&src, &dest, REBUILD).expect("install over dangling link");

        assert!(!missing.exists());
        assert_eq!(fs::read(dest).expect("read installed library"), LIBRARY);
    }

    #[test]
    fn replaces_hard_link_with_independent_copy() {
        let (_directory, src, dest) = library_paths();
        fs::hard_link(&src, &dest).expect("link to source");

        install_library(&src, &dest, REBUILD).expect("install over hard link");

        assert_eq!(fs::read(&dest).expect("read installed library"), LIBRARY);
        fs::write(dest, b"changed").expect("modify installed library");
        assert_eq!(fs::read(src).expect("read source"), LIBRARY);
    }

    #[cfg(unix)]
    #[test]
    fn preserves_source_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let (_directory, src, dest) = library_paths();
        fs::set_permissions(&src, fs::Permissions::from_mode(0o750)).expect("set source mode");

        install_library(&src, &dest, REBUILD).expect("install library");

        let mode = fs::metadata(dest)
            .expect("installed metadata")
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o750);
    }

    #[test]
    fn empty_source_preserves_installed_library() {
        let (directory, src, dest) = library_paths();
        fs::write(&src, b"").expect("empty source");
        fs::write(&dest, LIBRARY).expect("existing installation");

        let error = install_library(&src, &dest, REBUILD)
            .expect_err("empty source")
            .to_string();

        assert!(error.contains(&src.display().to_string()));
        assert!(error.contains(REBUILD));
        assert_eq!(fs::read(dest).expect("read existing installation"), LIBRARY);
        assert_eq!(stray_entries(directory.path()), Vec::<PathBuf>::new());
    }

    #[test]
    fn rejects_non_file_source() {
        let (directory, _src, dest) = library_paths();
        let src = directory.path().join("built-dir");
        fs::create_dir(&src).expect("directory in place of library");

        let error = install_library(&src, &dest, REBUILD)
            .expect_err("directory source")
            .to_string();

        assert!(error.contains("not a regular library file"));
        assert!(!dest.exists());
    }

    #[test]
    fn failed_replace_keeps_destination_and_leaves_no_temporary_file() {
        let (directory, src, dest) = library_paths();
        fs::create_dir(&dest).expect("directory in place of library");
        fs::write(dest.join("keep"), b"kept").expect("populate directory");

        let error = install_library(&src, &dest, REBUILD)
            .expect_err("cannot replace a directory")
            .to_string();

        assert!(error.contains(&format!("cannot replace {}", dest.display())));
        assert_eq!(
            fs::read(dest.join("keep")).expect("read kept file"),
            b"kept"
        );
        assert_eq!(stray_entries(directory.path()), Vec::<PathBuf>::new());
    }

    #[cfg(unix)]
    #[test]
    fn unreadable_source_keeps_installed_library() {
        use std::os::unix::fs::PermissionsExt;
        let (directory, src, dest) = library_paths();
        fs::write(&dest, b"previous library").expect("existing installation");
        fs::set_permissions(&src, fs::Permissions::from_mode(0o000))
            .expect("make source unreadable");
        if fs::read(&src).is_ok() {
            // Privileged users (e.g. root in a container) can read mode-000 files,
            // so the copy cannot be made to fail this way.
            return;
        }

        let error = install_library(&src, &dest, REBUILD)
            .expect_err("unreadable source")
            .to_string();

        assert!(error.contains(&format!("cannot copy {}", src.display())));
        assert_eq!(
            fs::read(&dest).expect("read existing installation"),
            b"previous library"
        );
        assert_eq!(stray_entries(directory.path()), Vec::<PathBuf>::new());
    }

    #[test]
    fn removes_stale_temporary_files() {
        let (directory, src, dest) = library_paths();
        let stale = directory.path().join(format!("{INSTALL_TEMP_PREFIX}stale"));
        fs::write(&stale, b"partial").expect("stale temporary file");

        install_library(&src, &dest, REBUILD).expect("install library");

        assert!(!stale.exists());
        assert_eq!(stray_entries(directory.path()), Vec::<PathBuf>::new());
    }

    #[test]
    fn installs_missing_library() {
        let (directory, src, dest) = library_paths();

        let bytes = install_library(&src, &dest, REBUILD).expect("install library");

        assert_eq!(bytes, LIBRARY.len() as u64);
        assert_eq!(fs::read(dest).expect("read installed library"), LIBRARY);
        assert_eq!(stray_entries(directory.path()), Vec::<PathBuf>::new());
    }

    #[test]
    fn rebuild_hint_cleans_the_requested_profile() {
        let hint = |profile| rebuild_hint("pecos-selene-x", profile);
        assert_eq!(
            hint("debug"),
            "run `cargo clean -p pecos-selene-x`, then `just build-selene debug`"
        );
        assert_eq!(
            hint("dev"),
            "run `cargo clean -p pecos-selene-x`, then `just build-selene dev`"
        );
        assert_eq!(
            hint("release"),
            "run `cargo clean --release -p pecos-selene-x`, then `just build-selene release`"
        );
        assert_eq!(
            hint("native"),
            "run `cargo clean --profile native -p pecos-selene-x`, then `just build-selene native`"
        );
        assert_eq!(
            hint("profiling"),
            "run `cargo clean --profile profiling -p pecos-selene-x`, then `cargo build --locked --profile profiling -p pecos-selene-x` and `pecos selene install --profile profiling`"
        );
    }
}
