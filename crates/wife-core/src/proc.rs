use std::process::{Child, Command, Stdio};

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
use windows_sys::Win32::Foundation::CloseHandle;
#[cfg(windows)]
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, SetPriorityClass, BELOW_NORMAL_PRIORITY_CLASS, CREATE_NO_WINDOW,
    HIGH_PRIORITY_CLASS,
};

/// Creates a Win32 Job Object that terminates all child processes when the parent exits.
#[cfg(windows)]
pub fn kill_children_on_exit() -> bool {
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return false;
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const _,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        if ok == 0 {
            CloseHandle(job);
            return false;
        }
        if AssignProcessToJobObject(job, GetCurrentProcess()) == 0 {
            CloseHandle(job);
            return false;
        }
        true
    }
}

#[cfg(not(windows))]
pub fn kill_children_on_exit() -> bool {
    false
}

pub fn spawn_hidden(
    program: &str,
    args: &[&str],
    cwd: Option<&std::path::Path>,
    fast: bool,
) -> std::io::Result<Child> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    #[cfg(windows)]
    {
        let flags = CREATE_NO_WINDOW
            | if fast {
                HIGH_PRIORITY_CLASS
            } else {
                BELOW_NORMAL_PRIORITY_CLASS
            };
        cmd.creation_flags(flags);
    }
    #[cfg(not(windows))]
    {
        let _ = fast;
    }
    cmd.stdin(Stdio::null());
    cmd.spawn()
}

pub fn boost_current_process_priority() {
    #[cfg(windows)]
    unsafe {
        let _ = SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    }
}

#[cfg(windows)]
pub fn kill_tree(pid: u32) {
    if pid == 0 {
        return;
    }
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
        TH32CS_SNAPPROCESS,
    };
    use windows_sys::Win32::System::Threading::{OpenProcess, TerminateProcess, PROCESS_TERMINATE};

    let mut children: Vec<(u32, u32)> = Vec::new();
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snap != INVALID_HANDLE_VALUE {
            let mut entry: PROCESSENTRY32W = std::mem::zeroed();
            entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
            if Process32FirstW(snap, &mut entry) != 0 {
                loop {
                    children.push((entry.th32ParentProcessID, entry.th32ProcessID));
                    if Process32NextW(snap, &mut entry) == 0 {
                        break;
                    }
                }
            }
            CloseHandle(snap);
        }
    }
    let mut stack = vec![pid];
    let mut order = Vec::new();
    while let Some(cur) = stack.pop() {
        order.push(cur);
        for &(parent, child) in &children {
            if parent == cur && child != cur && !order.contains(&child) && !stack.contains(&child) {
                stack.push(child);
            }
        }
    }
    for target in order.into_iter().rev() {
        unsafe {
            let handle = OpenProcess(PROCESS_TERMINATE, 0, target);
            if !handle.is_null() {
                let _ = TerminateProcess(handle, 1);
                CloseHandle(handle);
            }
        }
    }
}

#[cfg(not(windows))]
pub fn kill_tree(pid: u32) {
    let _ = pid;
}
