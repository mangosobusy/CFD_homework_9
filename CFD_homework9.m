%% SOD 激波管 – Roe + TVD + SSP-RK3
clear; clc; close all;

%% ========== 参数 ==========
gamma = 1.4;
N = 200;
L = 1.0;
dx = L / N;
x = linspace(dx/2, L-dx/2, N);
tEnd = 0.2;
CFL = 0.4;
eps_entropy = 0.1;      % 熵修正系数

%% 初始条件
rho = ones(1,N);
u   = zeros(1,N);
p   = ones(1,N);
rho(x>=0.5) = 0.125;
p(x>=0.5)   = 0.1;
E = p./((gamma-1)*rho) + 0.5*u.^2;
U_TVD = [rho; rho.*u; rho.*E];
U_1st = U_TVD;

%% ========== 辅助函数 ==========
function [rho, u, p, c] = primitive(U, g)
    rho = max(U(1,:), 1e-12);
    u = U(2,:) ./ rho;
    E = U(3,:) ./ rho;
    p = max((g-1)*rho.*(E - 0.5*u.^2), 1e-12);
    c = sqrt(g * p ./ rho);
end

function s = minmod(a, b)
    s = 0.5*(sign(a)+sign(b)) .* min(abs(a), abs(b));
end

function F = phys_flux(U, g)
    rho = U(1); u = U(2)/rho;
    p = (g-1)*(U(3) - 0.5*rho*u^2);
    F = [rho*u; rho*u^2 + p; u*(U(3)+p)];
end

function Fnum = roe_flux(UL, UR, g, eps)
    UL(1) = max(UL(1), 1e-12);
    UR(1) = max(UR(1), 1e-12);
    rL = UL(1); uL = UL(2)/rL; pL = (g-1)*(UL(3)-0.5*rL*uL^2);
    rR = UR(1); uR = UR(2)/rR; pR = (g-1)*(UR(3)-0.5*rR*uR^2);
    fL = phys_flux(UL, g);
    fR = phys_flux(UR, g);
    srL = sqrt(rL); srR = sqrt(rR);
    den = srL + srR;
    u_roe = (srL*uL + srR*uR)/den;
    H_L = (g*pL/rL)/(g-1) + 0.5*uL^2;
    H_R = (g*pR/rR)/(g-1) + 0.5*uR^2;
    H_roe = (srL*H_L + srR*H_R)/den;
    a_roe = sqrt(max((g-1)*(H_roe - 0.5*u_roe^2), 1e-12));
    % 熵修正
    l1 = max(abs(u_roe - a_roe), eps);
    l2 = max(abs(u_roe), eps);
    l3 = max(abs(u_roe + a_roe), eps);
    % 特征矩阵
    R = [1, 1, 1;
         u_roe - a_roe, u_roe, u_roe + a_roe;
         H_roe - u_roe*a_roe, 0.5*u_roe^2, H_roe + u_roe*a_roe];
    b1 = (g-1)/a_roe^2;
    b2 = 0.5*b1*(u_roe^2 + 2*H_roe);
    Lmat = [0.5*(b2 + u_roe/a_roe), -0.5*(b1*u_roe + 1/a_roe), 0.5*b1;
            1 - b2,                 b1*u_roe,                   -b1;
            0.5*(b2 - u_roe/a_roe), -0.5*(b1*u_roe - 1/a_roe), 0.5*b1];
    dU = UR - UL;
    alpha = Lmat * dU;
    diss = 0.5 * ( R(:,1)*l1*alpha(1) + R(:,2)*l2*alpha(2) + R(:,3)*l3*alpha(3) );
    Fnum = 0.5*(fL + fR) - diss;
end

function dUdt = rhs(U, dx, g, order, eps)
    [~, N] = size(U);
    Uex = [U(:,1), U, U(:,end)];
    F = zeros(3, N+1);
    for i = 1:N+1
        if order == 1
            UL = Uex(:,i);
            UR = Uex(:,i+1);
        else
            if i == 1 || i == N+1
                UL = Uex(:,i);
                UR = Uex(:,i+1);
            else
                idxL = i;
                idxR = i+1;
                % 左侧单元右重构
                dL = Uex(:,idxL) - Uex(:,idxL-1);
                dR = Uex(:,idxL+1) - Uex(:,idxL);
                s = minmod(dL, dR);
                UL = Uex(:,idxL) + 0.5*s;
                % 右侧单元左重构
                dL = Uex(:,idxR) - Uex(:,idxR-1);
                dR = Uex(:,idxR+1) - Uex(:,idxR);
                s = minmod(dL, dR);
                UR = Uex(:,idxR) - 0.5*s;
                % 保护：若密度或压力为负，回退到一阶
                if UL(1) < 1e-12 || UR(1) < 1e-12
                    UL = Uex(:,idxL);
                    UR = Uex(:,idxR);
                else
                    rL = UL(1); uL = UL(2)/rL; pL = (g-1)*(UL(3)-0.5*rL*uL^2);
                    rR = UR(1); uR = UR(2)/rR; pR = (g-1)*(UR(3)-0.5*rR*uR^2);
                    if pL < 1e-12 || pR < 1e-12
                        UL = Uex(:,idxL);
                        UR = Uex(:,idxR);
                    end
                end
            end
        end
        F(:,i) = roe_flux(UL, UR, g, eps);
    end
    dUdt = -(F(:,2:end) - F(:,1:end-1)) / dx;
end

function U = enforce_positivity(U, g)
    U(1,:) = max(U(1,:), 1e-12);
    for i = 1:size(U,2)
        rho = U(1,i);
        u = U(2,i)/rho;
        E = U(3,i)/rho;
        p = (g-1)*rho*(E - 0.5*u^2);
        if p < 1e-12
            E = 0.5*u^2 + 1e-12/((g-1)*rho);
            U(3,i) = rho * E;
        end
    end
end

function U_new = RK3(U, dt, dx, g, order, eps)
    U = enforce_positivity(U, g);
    L0 = rhs(U, dx, g, order, eps);
    U1 = U + dt*L0;
    U1 = enforce_positivity(U1, g);
    L1 = rhs(U1, dx, g, order, eps);
    U2 = 0.75*U + 0.25*(U1 + dt*L1);
    U2 = enforce_positivity(U2, g);
    L2 = rhs(U2, dx, g, order, eps);
    U_new = 1/3*U + 2/3*(U2 + dt*L2);
    U_new = enforce_positivity(U_new, g);
end

%% ========== 主循环 ==========
t = 0;
while t < tEnd
    [~, u_cur, ~, c_cur] = primitive(U_TVD, gamma);
    dt = CFL * dx / max(abs(u_cur) + c_cur);
    if t + dt > tEnd, dt = tEnd - t; end
    U_TVD = RK3(U_TVD, dt, dx, gamma, 2, eps_entropy);
    U_1st = RK3(U_1st, dt, dx, gamma, 1, eps_entropy);
    t = t + dt;
    fprintf('t = %.5f, dt = %.5f\n', t, dt);
end

%% ========== 绘图 ==========
[rho_TVD, u_TVD, p_TVD] = primitive(U_TVD, gamma);
[rho_1st, u_1st, p_1st] = primitive(U_1st, gamma);
figure('Position',[100,100,800,600]);
subplot(3,1,1);
plot(x, rho_1st, 'b--', x, rho_TVD, 'r-', 'LineWidth',1.5);
ylabel('\rho'); legend('一阶','TVD'); grid on;
subplot(3,1,2);
plot(x, u_1st, 'b--', x, u_TVD, 'r-', 'LineWidth',1.5);
ylabel('u'); grid on;
subplot(3,1,3);
plot(x, p_1st, 'b--', x, p_TVD, 'r-', 'LineWidth',1.5);
ylabel('p'); xlabel('x'); grid on;
sgtitle('SOD 激波管问题, t=0.2, N=200');