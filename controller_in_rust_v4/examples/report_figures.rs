//! Reproduces the numbers and figure data in the FA26 technical report (Figs. 4-5, T1 sweep,
//! closed-form vs RK4, one-shot vs binned, vertical-only vs tilted).
//! Run from controller_in_rust_v4/:  cargo run --release --example report_figures --features std
//! then:                             python3 analysis/plot_report_figures.py
use controller_in_rust_v4::aero::Atmosphere;
use controller_in_rust_v4::config::*;
use controller_in_rust_v4::predictor::{predict_apogee, solve_u_star, CoastState};
use std::io::Write;

fn rk4(atm:&Atmosphere,h:f64,vz:f64,tilt_deg:f64,u:f32,s:f32)->f64{
    let g=G_LOCAL as f64;
    let f=|y:[f64;3]|{let v=(y[1]*y[1]+y[2]*y[2]).sqrt();let k=atm.k_drag(y[0] as f32,v as f32,u,s) as f64;[y[1],-g-k*v*y[1],-k*v*y[2]]};
    let mut y=[h,vz,vz*tilt_deg.to_radians().tan()];let dt=0.002;
    loop{let k1=f(y);let y2=core::array::from_fn(|i|y[i]+0.5*dt*k1[i]);let k2=f(y2);
        let y3=core::array::from_fn(|i|y[i]+0.5*dt*k2[i]);let k3=f(y3);let y4=core::array::from_fn(|i|y[i]+dt*k3[i]);let k4=f(y4);
        let yn:[f64;3]=core::array::from_fn(|i|y[i]+dt/6.0*(k1[i]+2.0*k2[i]+2.0*k3[i]+k4[i]));
        if yn[1]<=0.0{let acc=(yn[1]-y[1])/dt;return y[0]+y[1]*y[1]/(-2.0*acc);} y=yn;}
}

fn main(){
    std::fs::create_dir_all("analysis/out").unwrap();
    let atm=Atmosphere::from_pad_pressure(91_300.0).unwrap();
    // (a) apogee vs u
    let mut fa=std::fs::File::create("analysis/out/apogee_vs_u.csv").unwrap();
    writeln!(fa,"u,start,mid,late").unwrap();
    let states=[(800.0f32,255.0f32,9.0f32),(1500.0,195.0,12.0),(2300.0,120.0,20.0)];
    for i in 0..=50{let u=i as f32/50.0;
        let a:Vec<f32>=states.iter().map(|&(h,v,t)|predict_apogee(&atm,&CoastState::new(h,v,t.to_radians()),u,1.0)).collect();
        writeln!(fa,"{},{},{},{}",u,a[0],a[1],a[2]).unwrap();}
    // (b) dA vs vz at h=1000, tilt 10
    let mut fb=std::fs::File::create("analysis/out/dA_vs_vz.csv").unwrap();
    writeln!(fb,"vz,u0,u25,u50,u75,u100").unwrap();
    for v in (10..=290).step_by(5){let v=v as f32;
        let r:Vec<String>=[0.0f32,0.25,0.5,0.75,1.0].iter().map(|&u|format!("{}",predict_apogee(&atm,&CoastState::new(1000.0,v,10f32.to_radians()),u,1.0)-1000.0)).collect();
        writeln!(fb,"{},{}",v,r.join(",")).unwrap();}
    // (c) RK4 comparison
    let mut worst=0.0f64;
    let mut fc=std::fs::File::create("rk4.csv").unwrap();writeln!(fc,"h,v,tilt,u,s,closed,rk4,diff").unwrap();
    for &(h,v,t) in &[(800.0f32,260.0f32,9.0f32),(1500.0,200.0,12.0),(2300.0,120.0,20.0),(2900.0,50.0,40.0)]{
      for &u in &[0.0f32,0.5,1.0]{for &s in &[0.7f32,1.0,1.4]{
        let p=predict_apogee(&atm,&CoastState::new(h,v,t.to_radians()),u,s) as f64;let r=rk4(&atm,h as f64,v as f64,t as f64,u,s);
        worst=worst.max((p-r).abs());writeln!(fc,"{h},{v},{t},{u},{s},{p:.2},{r:.2},{:.2}",p-r).unwrap();}}}
    println!("worst closed-form vs RK4: {worst:.3} m");
    // (d) single closed-form evaluation at coast start vs binned (vertical, u=0, s=1)
    for &(h,v,t) in &[(800.0f32,255.0f32,0.0f32),(800.0,255.0,9.0)]{
        let tr=(t as f32).to_radians(); let vair=v/tr.cos();
        let k=atm.k_drag(h,vair,0.0,1.0)/tr.cos();
        let one=h+ ( (1.0+k*v*v/G_LOCAL).ln()/(2.0*k));
        let bins=predict_apogee(&atm,&CoastState::new(h,v,tr),0.0,1.0);
        let r=rk4(&atm,h as f64,v as f64,t as f64,0.0,1.0);
        println!("state h={h} v={v} tilt={t}: one-shot {one:.1}  bins {bins:.1}  rk4 {r:.1}  one-shot-rk4 {:.1}",one as f64-r);
        // vertical-only prediction error when real tilt is t
        let vert=predict_apogee(&atm,&CoastState::new(h,v,0.0),0.0,1.0);
        println!("   vertical-only vs tilted bins: {:.1}", vert-bins);
    }
    // solver
    for &(h,v) in &[(800.0f32,255.0f32),(1200.0,225.0),(1600.0,195.0)]{
        let s=solve_u_star(&atm,&CoastState::new(h,v,9f32.to_radians()),1.0,TARGET_APOGEE_M,SOLVER_MAX_PREDICTIONS);
        println!("solve h={h} v={v}: {:?}",s);}
    // monotonicity sweep
    let mut viol=0u64;let mut n=0u64;
    for hi in 0..=30{for vi in 1..=29{for ti in 0..=6{for si in 0..=10{
        let st=CoastState::new(hi as f32*100.0,vi as f32*10.0,(ti as f32*7.5).to_radians());let s=0.6+0.1*si as f32;
        let mut prev=f32::INFINITY;for ui in 0..=10{let a=predict_apogee(&atm,&st,ui as f32/10.0,s);n+=1;if a>prev{viol+=1; if viol<=25 {println!("viol h={} v={} t={} s={} u={} a={} prev={}",hi*100,vi*10,ti as f32*7.5,s,ui,a,prev);}}prev=a;}}}}}
    println!("monotonicity: {viol} violations / {n} evaluations");
}
